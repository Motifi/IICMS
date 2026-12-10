import unittest

import numpy as np
import torch

from scripts.fit_qos_candidates import CandidateNet, features


class CandidateHistoryTest(unittest.TestCase):
    def test_ap_features_follow_identity_across_reordering_and_missingness(self):
        reports = np.zeros((1, 30, 4, 16), dtype=float)
        reports[..., 0] = 1
        reports[..., 1:6] = [0.12, 0.20, 0.25, 0.4, 0.6]
        reports[..., 6:11] = [0.2, 0.5, 0.1, 0.35, 0.7]
        reports[..., 11:16] = np.arange(1, 6)
        args = (np.ones(30), np.full(6, 100.), [4])
        expected, risk = features(reports, *args)
        for columns in (slice(1, 6), slice(6, 11), slice(11, 16)):
            reports[:, :, :-1, columns] = reports[:, :, :-1, columns][..., ::-1].copy()
        reordered, new_risk = features(reports, *args)
        np.testing.assert_array_equal(reordered, expected)
        np.testing.assert_array_equal(new_risk, risk)

        # A lagged AP drops out of the current top-five set. The newly ranked
        # AP has no historical reading even though its former rank had one.
        reports[:, 4, -1, 11] = 6
        missing, _ = features(reports, *args)
        np.testing.assert_array_equal(missing[0, :-1, 2:6], 0)
        self.assertEqual(missing[0, -1, 5], 1)

    def test_time_readout_reaches_flat_risk_head_under_matched_capacity(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2103)
            x = torch.randn(2, 4, 49)
            changed = x.clone()
            changed[:, 0] += torch.linspace(-3, 3, 49)
            sizes = []
            for name in ('current_mlp', 'history_mlp', 'history_transformer'):
                model = CandidateNet(name, 49).eval()
                sizes.append(sum(p.numel() for p in model.parameters()))
                with torch.no_grad():
                    before, after = model(x), model(changed)
                self.assertEqual(tuple(before.shape), (2, 19))
                if name == 'current_mlp':
                    torch.testing.assert_close(after, before, rtol=0, atol=0)
                else:
                    self.assertGreater((before - after).abs().max().item(), 1e-6)
            self.assertLess(max(sizes) / min(sizes), 1.01)
