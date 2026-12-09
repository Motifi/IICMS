import unittest

import numpy as np

from envs.paper_downlink import feasible_rates, paper_beams
from envs.physical_downlink import Schedule, downlink_links
from envs.paper_reward import paper_constraints, paper_reward


class PaperRewardTest(unittest.TestCase):
    def test_rate_thresholds_and_jt_copy_count(self):
        serving = [[1, 1, 0], [1, 0, 0], [0, 0, 1]]
        rates = [10, 8, 3]
        state = paper_constraints(rates, serving, [36, 9, 2], [10, 9, 3], xi=[2, 1, 1])
        np.testing.assert_equal(state.ap_load_mbps, [18, 10, 3])
        np.testing.assert_equal(state.ap_overloaded, [False, True, True])
        np.testing.assert_equal(state.ue_meets_qos, [True, False, True])
        # The JT UE consumes both serving links, contributes 10 Mbps once to
        # the system's 21 Mbps, and pays only for its overloaded serving AP.
        np.testing.assert_allclose(paper_reward(rates, serving, [36, 9, 2], [10, 9, 3],
                                                xi=[2, 1, 1], phi1=0.5, phi2=2), [14, 0, 17.5])

    def test_delivered_utility_attempted_overload(self):
        serving = [[1, 1], [1, 0]]
        args = ([4, 1], serving, [5, 4], [4, 2])
        np.testing.assert_equal(paper_reward(*args, phi1=1, phi2=2), [1, 0])
        np.testing.assert_equal(paper_reward(*args, phi1=1, phi2=2, attempted_rates_mbps=[6, 2]), [-3, -2])

    def test_rejects_invalid_inputs(self):
        for options in ({'xi': 0.5}, {'phi2': -1}, {'attempted_rates_mbps': [np.nan]},
                        {'attempted_rates_mbps': [1, 2]}):
            with self.assertRaises(ValueError):
                paper_reward([3], [[1]], [4], [2], **options)
        with self.assertRaises(ValueError):
            paper_reward([1], [[2]], [2], [1])


class PaperEquationCrossCheck(unittest.TestCase):
    def test_jt_power_sum_and_tightest_ap_allowance(self):
        # One receive antenna and two single-antenna APs. No leakage constraints:
        # the stacked SLNR direction is [2,1], and the first AP limits scaling.
        channel = np.array([[[2.], [1.]]], dtype=complex)
        schedule = Schedule.from_clusters([0], [np.array([0, 1])], 2)
        beams = paper_beams(channel, schedule, power_w=1., noise_w=1.)
        np.testing.assert_allclose(beams[0,:,0], [1., 0.5])
        signal, interference, sinr, _ = downlink_links(channel, beams, 1., 'power')
        np.testing.assert_allclose([signal, interference, sinr], [[4.25], [0.], [4.25]])
        coherent, *_ = downlink_links(channel, beams, 1., 'coherent')
        np.testing.assert_allclose(coherent, [6.25])

    def test_feasible_projection_consistent_with_reward(self):
        # r0 consumes both APs. One feasible bottleneck factor applies to every
        # copy, while UE1 is unaffected by the low capacity of its neighbor.
        serving = np.array([[1, 1], [0, 1]], dtype=bool)
        attempted = np.array([12., 8.])
        capacity = np.array([8., 48.])
        actual, offered, _, _ = feasible_rates(attempted, serving, capacity, xi=2.)
        np.testing.assert_allclose(offered, [12., 20.])
        np.testing.assert_allclose(actual, [4., 8.])
        after = paper_constraints(actual, serving, capacity, [4., 8.], xi=2.)
        self.assertFalse(after.ap_overloaded.any())
        self.assertTrue(after.ue_meets_qos.all())
        np.testing.assert_allclose(after.ap_load_mbps, [4., 12.])
        reward = paper_reward(actual, serving, capacity, [4., 8.], xi=2., phi1=.5, phi2=1.,
                              attempted_rates_mbps=attempted)
        np.testing.assert_allclose(reward, [9., 8.])
