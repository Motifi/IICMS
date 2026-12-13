"""Observation and execution contracts for the two 16-input per-UE actors."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from scripts import peer_assess
from scripts.peer_control import Window, original_obs
from scripts.peer_features import DIM, FEATURES, tokens
from scripts.peer_light import actor_inputs, observe
from scripts.peer_models import make_actor, make_critic


KINDS = ('paper_load', 'paper_gain')
COUNT = FEATURES.index('primary_count')
SNR = FEATURES.index('snr_db')


class PeerLightTest(unittest.TestCase):
    def test_batched_selection_ignores_unused_fields_without_mutating_the_teacher_data(self):
        rng = np.random.default_rng(41)
        raw = rng.normal(size=(2, 3, 30, 11)).astype(np.float32)
        features = rng.normal(size=(2, 3, 30, 5, DIM)).astype(np.float32)
        before_raw, before_features = raw.copy(), features.copy()
        for kind in KINDS:
            with self.subTest(kind=kind):
                expected = np.concatenate((before_raw, before_features[..., COUNT]), axis=-1)
                other_raw = raw.copy()
                other_features = np.full_like(features, 99.)
                other_features[..., COUNT] = features[..., COUNT]
                if kind == 'paper_gain':
                    expected[..., 1:6] = before_features[..., SNR]
                    other_features[..., SNR] = features[..., SNR]
                    other_raw[..., 1:6] = -77.
                actual = actor_inputs(kind, raw, features)
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(actor_inputs(kind, other_raw, other_features), expected)
                np.testing.assert_array_equal(raw, before_raw)
                np.testing.assert_array_equal(features, before_features)

    def test_live_and_offline_match_at_reset_and_after_delayed_telemetry(self):
        sim = Window('main', 74798, 4)
        self.addCleanup(sim.close)
        c = sim.c
        initial = {kind: observe(c, kind).copy() for kind in KINDS}
        for t in range(3):
            if t:
                sim.advance(np.tile([0, 4, 8], 10), 1)
            raw, features = original_obs(c), tokens(c)
            order = c._candidate_ap_order()
            counts = np.bincount(order[:, 0], minlength=c.ap_num) / c.physical_parameters.max_ap_streams
            for kind in KINDS:
                live = observe(c, kind)
                self.assertEqual(live.shape, (30, 16))
                self.assertEqual(live.dtype, np.float32)
                np.testing.assert_array_equal(live, actor_inputs(kind, raw, features))
                np.testing.assert_array_equal(live[:, 11:], counts[order])
                if t < 2:
                    np.testing.assert_array_equal(live, initial[kind])
                else:
                    self.assertGreater(np.count_nonzero(live[:, 0]), 0)
                    self.assertFalse(np.array_equal(live, initial[kind]))
        reported = {kind: observe(c, kind).copy() for kind in KINDS}
        c.mu[:] = np.nan
        c.users_xy[:] = np.nan
        c._last_physical_metrics = None
        c._pending_reports = [object()]
        for kind in KINDS:
            np.testing.assert_array_equal(observe(c, kind), reported[kind])

    def test_actor_gradients_are_local_and_critic_keeps_original_joint_input(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(41)
            for kind in KINDS:
                actor = make_actor(kind)
                self.assertEqual([tuple(p.shape) for p in actor.parameters() if p.ndim == 3],
                                 [(30, 16, 32), (30, 32, 32), (30, 32, 9)])
                self.assertEqual(sum(isinstance(m, torch.nn.ReLU) for m in actor.modules()), 2)
                x = torch.randn(4, 30, 16, requires_grad=True)
                logits = actor(x)
                self.assertEqual(logits.shape, (4, 30, 9))
                logits[:, 7].square().sum().backward()
                others = torch.arange(30) != 7
                self.assertEqual(torch.count_nonzero(x.grad[:, others]).item(), 0)
                self.assertGreater(x.grad[:, 7].abs().sum().item(), 0)
                for p in actor.parameters():
                    self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertGreater(p.grad[7].abs().sum().item(), 0)
                    self.assertEqual(torch.count_nonzero(p.grad[others]).item(), 0)
            critic = make_critic()
            self.assertEqual(tuple(next(critic.parameters()).shape), (30, 330, 32))
            self.assertEqual(critic(torch.randn(2, 30, 11)).shape, (2, 30))

    def test_evaluator_replays_both_light_checkpoints(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            torch.manual_seed(42)
            scenarios = set()
            for kind in KINDS:
                actor = make_actor(kind).eval()
                path = root/kind/'final.pt'
                path.parent.mkdir()
                torch.save(dict(kind=kind, actor=actor.state_dict(), seed=42,
                                panel='main', period=2), path)
                spec, = peer_assess.describe_models([path], None, 4)
                run = peer_assess.run((root, spec, 74798, 4))
                scenarios.add(run['scenario'])
                sim = Window('main', 74798, 4)
                self.addCleanup(sim.close)
                with np.load(root/f"{spec['policy']}-2"/'74798'/'trace.npz') as trace, torch.no_grad():
                    self.assertEqual(trace['actions'].shape, (2, 30))
                    for i, actual in enumerate(trace['actions']):
                        x = actor_inputs(kind, original_obs(sim.c), tokens(sim.c))
                        expected = actor(torch.from_numpy(x)[None])[0].argmax(-1).numpy()
                        np.testing.assert_array_equal(actual, expected)
                        rates, _, _ = sim.advance(expected, 2)
                        np.testing.assert_allclose(trace['window_ue_mbps'][i], rates, atol=1e-8)
            self.assertEqual(len(scenarios), 1)


if __name__ == '__main__':
    unittest.main()
