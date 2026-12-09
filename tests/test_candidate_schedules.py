import unittest
from types import SimpleNamespace
import numpy as np
from envs.physical_downlink import Schedule
from scripts.probe_paper_causal_channel_search import action_menu


class ActionMenuTests(unittest.TestCase):
    def test_masks_match_scalar_schedule_for_each_subset_and_order(self):
        actions = [(0, 3), (1, 3), (0, 2), (1, 2), (2, 1)]
        ranks = [(0, 1, 2), (0, 1, 2), (1, 3), (1, 3), (0,)]
        order = np.array([[2, 1, 3, 0], [3, 2, 0, 1], [0, 3, 2, 1]])
        for ranking in (order, order[:, ::-1]):
            core = SimpleNamespace(joint_actions=actions, joint_action_cluster_ranks=ranks,
                                   agent_num=3, ap_num=4, _candidate_ap_order=lambda:ranking)
            mode, serving, protect = action_menu(core)
            for i, ((kind, _), subset) in enumerate(zip(actions, ranks)):
                expected = Schedule.from_clusters(np.full(3,kind),ranking[:,subset],4)
                for got, field in [(mode, "mode"), (serving, "serving"), (protect, "protect")]:
                    np.testing.assert_array_equal(got[i],getattr(expected,field))
