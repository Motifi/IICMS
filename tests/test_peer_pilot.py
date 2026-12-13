"""Training and offline diagnostic checks for the peer-CSI study."""
import unittest

import torch

from scripts.peer_counterfactual import describe, LABELS
from scripts.peer_pilot import mode_weights


class PeerPilotTest(unittest.TestCase):
    def test_warmup_weights_pool_cluster_sizes_and_follow_label_order(self):
        names = ['JT_L5', 'CB_L3', 'NC', 'CB_L2', 'JT_L2']
        y = torch.tensor([2] * 9 + [3] * 3 + [1, 4])
        weights = mode_weights(y, names)
        torch.testing.assert_close(weights[y].mean(), torch.tensor(1.0))
        torch.testing.assert_close(weights / weights[2], torch.tensor([3., 1.5, 1., 1.5, 3.]))
        sparse = mode_weights(torch.tensor([2, 2]), names)
        self.assertTrue(torch.isfinite(sparse).all())
        self.assertEqual(float(sparse[2]), 1.)

    def test_both_two_step_policies_get_their_best_continuation(self):
        records = [dict(first_mbps=[5., 9., 7.], base_index=0,
                        second_mbps=[[0., 0., 0.], [7., 0., 0.], [0., 15., 0.]])]
        stats = describe(records, LABELS)
        self.assertEqual(stats['strict_leads_by_one'], dict(NC=0, CB=1, JT=0))
        self.assertEqual(stats['one_step_gain_over_background_mbps'], 4.)
        self.assertEqual(stats['mean_two_step_gain_mbps'], 3.)
        self.assertEqual(stats['reversals_over_one'], 1)


if __name__ == '__main__':
    unittest.main()
