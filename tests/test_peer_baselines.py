import unittest
from argparse import Namespace
from dataclasses import replace

import numpy as np

from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from utils.peer_baselines import FIXED, SUPPORTED, choose_actions


class PeerBaselineTest(unittest.TestCase):
    def make_core(self, users=30, aps=30):
        env = IICMSMobileDiscreteActionEnv()
        self.addCleanup(env.close)
        env.configure(Namespace(
            radio_model='physical', num_aps=aps, num_agents=users, antennas_per_ap=4,
            slot_dt=0.01, radio_block_ms=2.5, cluster_sizes='2,3,4,5', seed=87501,
            csi_aging=1, backhaul_lo=70e6, backhaul_hi=130e6, traffic_mbps=80,
            fronthaul_queue=1, fronthaul_buffer_s=0.1, peer_csi='matrix',
        ))
        env.seed(87501)
        env.reset()
        return env.env

    def test_all_fixed_policies_use_environment_mapping(self):
        core = self.make_core()
        self.assertEqual(set(FIXED), set(core.action_names))
        for name in FIXED:
            result = choose_actions(core, name)
            self.assertEqual(result.dtype, np.int64)
            np.testing.assert_array_equal(result, np.full(core.agent_num, core.action_names.index(name)))
        with self.assertRaises(ValueError):
            choose_actions(core, 'invalid')

    def test_gap_thresholds_and_ties(self):
        core = self.make_core(4, 5)
        core._radio_report.gain[:] = 0
        core._radio_report.gain[:, 0] = [1, 10**0.3, 9.99, 10]
        core._radio_report.gain[:, 1] = 1
        actions = choose_actions(core, 'gap')
        self.assertEqual([core.action_names[i] for i in actions], ['JT_L2', 'CB_L2', 'CB_L2', 'NC'])

    def test_ignores_unreported_state_and_never_advances_the_radio(self):
        core = self.make_core()
        expected = {name: choose_actions(core, name) for name in SUPPORTED}
        old_report = core._radio_report
        reported_gain = old_report.gain.copy()
        core.mu[:] = np.nan
        core._last_physical_metrics = {'rate': np.full(core.agent_num, np.nan)}
        core._pending_reports = [object()]
        core._radio = None
        for name in SUPPORTED:
            np.testing.assert_array_equal(choose_actions(core, name), expected[name])
        np.testing.assert_array_equal(old_report.gain, reported_gain)
        self.assertEqual(core._t, 0)
        core._radio_report = None
        for name in ('greedy', 'gap'):
            with self.assertRaises(ValueError):
                choose_actions(core, name)

    def test_greedy_reserves_capacity_for_reported_work(self):
        core = self.make_core(1, 5)
        core._radio_report.gain[:] = [[1e-11, 0.8e-11, 0, 0, 0]]
        core.backhaul_caps[:] = 120e6
        self.assertEqual(core.action_names[choose_actions(core, 'greedy')[0]], 'JT_L2')
        core._radio_report.metrics['fronthaul_queue_delay_ms'] = np.array([0, 10, 0, 0, 0])
        self.assertEqual(core.action_names[choose_actions(core, 'greedy')[0]], 'NC')
        core._radio_report.metrics.clear()
        core.backhaul_caps[1] = 0
        self.assertEqual(core.action_names[choose_actions(core, 'greedy')[0]], 'NC')

    def test_greedy_respects_stream_competition(self):
        core = self.make_core(2, 5)
        core._radio_report.gain[:] = [[1e-11, 0.8e-11, 0, 0, 0], [0.8e-11, 1e-11, 0, 0, 0]]
        core.backhaul_caps[:] = 120e6
        core.physical_parameters = replace(core.physical_parameters, max_ap_streams=1)
        names = [core.action_names[i] for i in choose_actions(core, 'greedy')]
        self.assertEqual(names, ['CB_L2', 'CB_L2'])


if __name__ == '__main__':
    unittest.main()
