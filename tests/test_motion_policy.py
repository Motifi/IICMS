"""Causal inputs, alignment, credit and matched MAPPO contracts."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.motion_credit import features
from scripts.motion_data import Memory, Window, CONF, align
from scripts.motion_model import Actor, KINDS
from scripts.peer_control import baseline
from scripts.peer_features import tokens


class MotionPolicyTests(unittest.TestCase):
    def test_alignment_with_rank_swaps_and_missing_aps(self):
        old = np.array([[12,21,2,3,4],[13,7,9,2,25]])
        now = np.array([[21,12,27,2,9],[7,21,13,9,14]])
        value = np.stack([old, old+100], axis=-1)
        out = align(now, old, value)
        np.testing.assert_array_equal(out[...,0], [[21,12,0,2,0],[7,0,13,9,0]])
        np.testing.assert_array_equal(out[...,1], [[121,112,0,102,0],[107,0,113,109,0]])

    def test_no_live_position_or_radio_access(self):
        with patch.dict(CONF['common'], ue_speed=30.):
            sim = Window('main', 87501, 20)
        try:
            mem = Memory()
            start = mem(sim.c)
            self.assertFalse(start[:, :-1].any())
            np.testing.assert_array_equal(start[:, -1, :, :26], tokens(sim.c))
            np.testing.assert_array_equal(start[:, -1, :, 26], 0.)
            sim.advance(baseline(sim.c, 'greedy'), 10)
            self.assertLess(sim.c._radio_report.measured_at, sim.c._radio.time)
            self.assertLessEqual(sim.c._radio_report.ready_at, sim.c._radio.time)
            safe = copy.copy(sim.c)
            safe._speed = safe._velocity = safe._waypoints = safe.users_xy = None
            safe._last_physical_metrics = safe._radio = safe.mu = None
            x = copy.deepcopy(mem)(safe)
            np.testing.assert_array_equal(x, mem(sim.c))
            self.assertTrue(np.allclose(x[:, -1, :, 26], 1., atol=1.e-4))
            self.assertTrue(np.all((x[:, -1, :, 27] > .35) & (x[:, -1, :, 27] < .45)))
        finally:
            sim.close()

    def test_actor_shape_mask_history_and_counts(self):
        torch.manual_seed(64)
        x = torch.rand(2, 4, 5, 36)
        x[..., -1] = 1.
        self.assertEqual(tuple(features(x).shape), (2,106))
        for k in KINDS:
            model = Actor(k).eval()
            with torch.inference_mode():
                y = model(x)
                self.assertEqual(tuple(y.shape), (2,9))
                self.assertTrue(torch.isfinite(y).all())
                altered = x.clone()
                altered[:, 0, :, :26] += 1
                self.assertEqual(torch.equal(y, model(altered)), k == 'current')
                if k == 'st':
                    altered[:, 0, :, -1] = 0
                    masked = altered.clone()
                    masked[:, 0, :, :26] -= .25
                    torch.testing.assert_close(model(masked), model(altered))
                if k == 'blind_speed':
                    altered = x.clone()
                    altered[..., 26:30] += 1
                    torch.testing.assert_close(y, model(altered))
        sizes = [sum(p.numel() for p in Actor(k).parameters()) for k in ('st','mlp')]
        self.assertLess(abs(sizes[0]/sizes[1]-1), .001)


if __name__ == '__main__':
    unittest.main()
