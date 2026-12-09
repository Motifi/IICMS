from argparse import Namespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from envs.paper_downlink import PaperParameters, feasible_rates, paper_beams
from envs.env_wrappers import DummyVecEnv
from envs.paper_torch import paper_radio_slots
from envs.physical_downlink import Schedule, downlink_links
from tests.test_paper_radio import environment


class PaperTorchRadioTests(unittest.TestCase):
    def compare_backend(self, device):
        rng = np.random.default_rng(87519)
        shape = (3, 7, 6, 4)
        h = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        tx = h + .1 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
        modes = np.stack((np.full(7, 2), np.arange(7) % 3, np.zeros(7, dtype=int)))
        schedules = [Schedule.from_clusters(row, [rng.choice(6, 1 if mode == 2 else 2 + ue % 4, replace=False)
                                                  for ue, mode in enumerate(row)], 6) for row in modes]
        caps = rng.uniform(1e7, 1e8, (3, 6))
        caps[1, 0] = 0
        kwargs = dict(power_w=.2, noise_w=.01, bandwidth_hz=2e7, xi=1.25)
        values = paper_radio_slots(h, tx, modes, np.stack([s.serving for s in schedules]),
                                   np.stack([s.protect for s in schedules]), caps, device=device, **kwargs)
        for i, schedule in enumerate(schedules):
            beams = paper_beams(h[i], schedule, .2, .01)
            signal, interference, sinr, leakage = downlink_links(tx[i], beams, .01, 'power')
            air = 2e7 * np.log2(1 + sinr)
            rates, offered, ap_scale, ue_scale = feasible_rates(air, schedule.serving, caps[i], 1.25)
            reference = (signal, interference, sinr, leakage, air, rates, offered, ap_scale, ue_scale,
                         rates @ schedule.serving, (abs(beams) ** 2).sum(axis=(0, 2)))
            for output, expected in zip(values, reference):
                np.testing.assert_allclose(output[i], expected, rtol=1e-9, atol=1e-10)
            self.assertTrue(np.all(values[-1][i] <= .2 + 1e-12))
            self.assertTrue(np.all(values[-2][i] <= caps[i] / 1.25 + 1e-7))

        reference = environment(15)
        other = environment(15, paper_radio_device=device)
        self.assertEqual(other.env._radio.params.paper_radio_device, device)
        for step in range(5):
            actions = np.eye(9)[(np.arange(6) + step) % 9]
            reference.step_compact(actions)
            other.step_compact(actions)
            a = reference.env._last_physical_metrics
            b = other.env._last_physical_metrics
            for key in ('rate', 'rate_pre', 'effective_load', 'offered_load', 'backhaul_scale', 'max_ap_power'):
                np.testing.assert_allclose(a[key], b[key], rtol=1e-8, atol=1e-7, err_msg=key)
            np.testing.assert_array_equal(reference.env._radio.state, other.env._radio.state)

        def make_worker(seed, backend):
            worker = environment(15, paper_radio_device=backend)
            worker.seed(seed)
            worker.env.episode_limit = 3
            return worker

        seeds = [87519, 87520]
        vec = DummyVecEnv([lambda seed=seed: make_worker(seed, device) for seed in seeds])
        baseline = DummyVecEnv([lambda seed=seed: make_worker(seed, 'numpy') for seed in seeds])
        np.testing.assert_array_equal(vec.reset(), baseline.reset())
        with patch('envs.paper_torch.paper_radio_slots', wraps=paper_radio_slots) as kernel:
            for step in range(5):
                actions = np.stack([np.eye(9)[(np.arange(6) + step + rank) % 9] for rank in range(2)])
                if step % 2:
                    a, b = baseline.step(actions), vec.step(actions)
                    for ua, ub in zip(a[3].flat, b[3].flat):
                        self.assertAlmostEqual(ua['inst_rate'], ub['inst_rate'], places=4)
                else:
                    a = baseline.step_compact(actions, per_env=True)
                    b = vec.step_compact(actions, per_env=True)
                    for sa, sb in zip(a[3], b[3]):
                        for name in sa:
                            np.testing.assert_allclose(sa[name], sb[name], rtol=1e-8, atol=1e-7)
                for va, vb in zip(a[:3], b[:3]):
                    np.testing.assert_allclose(va, vb, rtol=1e-7, atol=1e-7)
                self.assertEqual(kernel.call_count, step + 1)
                self.assertEqual(kernel.call_args.args[0].shape[0], len(seeds))
        baseline.close()
        vec.close()

    def test_cpu(self):
        self.compare_backend('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda(self):
        self.compare_backend('cuda')

    def test_explicit_selection_and_old_configuration(self):
        self.assertEqual(PaperParameters.from_args(Namespace()).paper_radio_device, 'numpy')
        with patch('torch.cuda.is_available', return_value=False), self.assertRaisesRegex(RuntimeError, 'unavailable'):
            PaperParameters(paper_radio_device='cuda')
        with self.assertRaises(ValueError):
            PaperParameters(paper_radio_device='auto')
