import unittest

import numpy as np
import torch

from scripts.peer_study import build
from scripts.peer_tokens import DIM, FEATURES, LABELS, PeerActor, tokens


class PeerFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.env, _ = build('main', 74877, 'matrix', 8)
        self.addCleanup(self.env.close)
        self.core = self.env.env

    def test_features_are_causal_and_only_use_arrived_telemetry(self):
        c = self.core
        before = tokens(c)
        self.assertEqual(before.shape, (30, 5, DIM))
        self.assertEqual(before.dtype, np.float32)
        self.assertTrue(np.isfinite(before).all())
        self.assertTrue((before[..., FEATURES.index('nc')] == 1).all())
        self.assertEqual(tuple(c.action_names), LABELS)
        a = np.eye(9)[np.tile([0, 4, 8], 10)]
        self.env.step_compact(a)
        np.testing.assert_array_equal(before, tokens(c))
        self.env.step_compact(a)
        after = tokens(c)
        self.assertFalse(np.array_equal(before, after))
        c._radio = None
        c._pending_reports = [object()]
        c._last_physical_metrics = None
        c.users_xy[:] = np.nan
        c.mu[:] = np.nan
        np.testing.assert_array_equal(after, tokens(c))
        c._radio_report = None
        with self.assertRaisesRegex(ValueError, 'arrived'):
            tokens(c)

    def test_pilots_capacity_and_load_have_distinct_units(self):
        c = self.core
        r = c._radio_report
        order = c._candidate_ap_order()
        ap = order[0, 1]
        r.metrics.update(
            fronthaul_delivered_copies_bits=c.backhaul_caps * c.slot_dt / 3,
            fronthaul_queue_ratio=np.full(30, .65),
            fronthaul_queue_delay_ms=np.full(30, 7.),
            ap_streams=np.ones(30),
            serving_fraction=np.zeros((30, 30)),
        )
        r.mode[0] = 1
        r.clusters[0] = order[0, :2]
        r.metrics['serving_fraction'][0, order[0, 0]] = 1.
        v = tokens(c)
        self.assertAlmostEqual(v[0, 1, FEATURES.index('delivered_copies')], 1/3)
        self.assertAlmostEqual(v[0, 1, FEATURES.index('pending_delay')], .7)
        self.assertAlmostEqual(v[0, 1, FEATURES.index('buffer_fraction')], .65)
        self.assertAlmostEqual(v[0, 1, FEATURES.index('stream_fraction')], .25)
        np.testing.assert_array_equal(v[0, :, FEATURES.index('cb_nontransmitter')], [0, 1, 0, 0, 0])
        self.assertAlmostEqual(v[0, 1, FEATURES.index('primary_count')], (order[:, 0] == ap).sum()/4)
        quality = FEATURES.index('pilot_quality')
        r.gain[1, ap] += 100*r.gain[0, ap]
        self.assertEqual(tokens(c)[0, 1, quality], v[0, 1, quality])
        r.gain[10, ap] += 100*r.gain[0, ap]
        self.assertLess(tokens(c)[0, 1, quality], v[0, 1, quality])

    def test_both_actors_are_differentiable_and_independent_across_users(self):
        x = torch.from_numpy(tokens(self.core))[None].repeat(2, 1, 1, 1)
        counts = []
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            for kind in ('attention', 'dense'):
                actor = PeerActor(kind)
                counts.append(sum(p.numel() for p in actor.parameters()))
                y = actor(x)
                self.assertEqual(y.shape, (2, 30, 9))
                torch.testing.assert_close(y[0], y[1])
                z = x.clone()
                z[0, 0] = z[0, 0].flip(0)
                changed = actor(z)
                torch.testing.assert_close(y[:, 1:], changed[:, 1:])
                self.assertFalse(torch.allclose(y[0, 0], changed[0, 0]))
                y.square().mean().backward()
                for p in actor.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
        self.assertLess(max(counts) / min(counts), 1.05)
        with self.assertRaises(ValueError):
            PeerActor('other')


if __name__ == '__main__':
    unittest.main()
