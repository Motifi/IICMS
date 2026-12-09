import unittest
from argparse import Namespace

import numpy as np

from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from utils.causal_greedy import greedy_actions


class CausalGreedyTest(unittest.TestCase):
    def test_search_uses_arrived_report_and_finite_budget(self):
        env = IICMSMobileDiscreteActionEnv()
        env.configure(Namespace(seed=117, radio_model='physical', num_aps=8, num_agents=6,
                                antennas_per_ap=4, cluster_sizes='2,3,4,5'))
        env.reset()
        core = env.env
        before, count = greedy_actions(core, rounds=2)
        core.mu[:] = 0
        core.users_xy[:] = 0
        core._fronthaul_queue_bits[:] = 1e15
        after, repeated_count = greedy_actions(core, rounds=2)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(count, repeated_count)
        self.assertGreaterEqual(count, core.agent_num * len(core.joint_actions))
        self.assertLessEqual(count, 2 * core.agent_num * len(core.joint_actions))
        self.assertTrue(np.all((before >= 0) & (before < len(core.joint_actions))))

        # A newly arrived congestion report makes transport-limited ties at all
        # UEs. Strict improvement retains the NC initialization after one sweep.
        self.assertGreater(len(set(before)), 1)
        core._radio_report.metrics['fronthaul_queue_bits'] = 2 * core.slot_dt * core.backhaul_caps
        stalled, count = greedy_actions(core, rounds=2)
        np.testing.assert_array_equal(stalled, np.full(core.agent_num, core.action_names.index('NC')))
        self.assertEqual(count, core.agent_num * len(core.joint_actions))
