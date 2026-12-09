import unittest
from argparse import Namespace

import numpy as np

from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from envs.paper_downlink import PaperParameters, feasible_rates, paper_beams
from envs.paper_reward import paper_reward
from envs.physical_downlink import Schedule, downlink_links


def environment(speed, aging=True, **settings):
    args = dict(radio_model='paper', num_agents=6, num_aps=7, antennas_per_ap=4,
                cluster_sizes='2,3,4,5', slot_dt=.5, ue_speed=speed, mobility='rwp',
                csi_aging=int(aging), backhaul_lo=50e6, backhaul_hi=200e6, seed=87509,
                ap_min_distance=0, obs_frames=2, reward_mode='paper', rate_req_lo_mbps=2,
                rate_req_hi_mbps=20, reset_ues=1)
    env = IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**(args | settings)))
    env.seed(args['seed'])
    env.reset()
    return env


class PaperRadioTests(unittest.TestCase):
    def test_local_mrt_slnr_and_stacked_joint_slnr(self):
        rng = np.random.default_rng(11)
        h = rng.normal(size=(4, 3, 2)) + 1j * rng.normal(size=(4, 3, 2))
        schedule = Schedule.from_clusters([2, 1, 0, 2], [[0], [0, 1], [1, 2], [2]], 3)
        beams = paper_beams(h, schedule, .2, .13)
        for ue in range(4):
            aps = np.flatnonzero(schedule.serving[ue])
            direction = beams[ue, aps].reshape(-1)
            wanted = h[ue, aps].reshape(-1)
            if schedule.mode[ue] == 2:
                np.testing.assert_allclose(direction / np.linalg.norm(direction), wanted / np.linalg.norm(wanted))
                continue
            cov = .13 * np.eye(len(wanted), dtype=complex)
            for j in range(4):
                if j != ue and np.any((schedule.serving | schedule.protect)[j, aps]):
                    hj = h[j, aps].reshape(-1)
                    cov += np.outer(hj, hj.conj())
            mapped = cov @ direction
            np.testing.assert_allclose(mapped / np.linalg.norm(mapped), wanted / np.linalg.norm(wanted))
        self.assertTrue(np.all(np.sum(abs(beams) ** 2, axis=(0, 2)) <= .2 + 1e-12))
        np.testing.assert_array_equal(beams[~schedule.serving], 0)

    def test_eq5_adds_ap_powers_and_counts_a_single_ue_rate(self):
        h = np.array([[[1], [-1]]], dtype=complex)
        w = np.array([[[1], [1]]], dtype=complex)
        desired, interference, sinr, _ = downlink_links(h, w, 1, 'power')
        np.testing.assert_array_equal(desired, [2])
        np.testing.assert_array_equal(interference, [0])
        np.testing.assert_array_equal(sinr, [2])
        serving = np.ones((1, 2), dtype=bool)
        rates, _, _, _ = feasible_rates(np.log2(1 + sinr) * 20e6, serving, np.array([20e6, 30e6]), 2)
        np.testing.assert_allclose(rates, [10e6])
        np.testing.assert_allclose(rates @ serving, [10e6, 10e6])
        self.assertEqual(rates.sum(), 10e6)

    def test_mixed_serving_respects_every_backhaul_budget(self):
        serving = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]], dtype=bool)
        rates, offered, _, _ = feasible_rates(np.array([10., 30., 60.]), serving, np.array([20., 40., 0.]), 2.)
        np.testing.assert_allclose(offered, [40., 30., 60.])
        np.testing.assert_allclose(rates, [2.5, 7.5, 0.])
        self.assertTrue(np.all((rates @ serving) <= [10, 20, 0]))
        for invalid in ({'paper_xi': .99}, {'paper_markov_keep': 1.01}, {'paper_csi_age_ms': -1}):
            with self.assertRaises(ValueError):
                PaperParameters(**invalid)

    def test_perfect_csi_static_topology_still_has_markov_fading(self):
        a = environment(0)
        b = environment(0, aging=False)
        x = a.env.users_xy.copy()
        actions = np.eye(9)[np.arange(6) % 9]
        rates = []
        for _ in range(10):
            first = a.step_compact(actions)
            second = b.step_compact(actions)
            np.testing.assert_array_equal(first[0], second[0])
            np.testing.assert_array_equal(first[1], second[1])
            m = a.env._last_physical_metrics
            rates.append(m['rate'].copy())
            np.testing.assert_array_equal(m['csi_age_ms'], 0.)
        np.testing.assert_array_equal(x, a.env.users_xy)
        self.assertGreater(np.max(np.ptp(rates, axis=0)), 0.)

    def test_mobile_aging_changes_beams_with_identical_mobility_and_true_channel(self):
        a, b = environment(30), environment(30, aging=False)
        pair_a = a.env._radio.channel_pair(a.env.mu, a.env.mu)
        pair_b = b.env._radio.channel_pair(b.env.mu, b.env.mu)
        np.testing.assert_array_equal(pair_a[1], pair_b[1])
        self.assertFalse(np.array_equal(*pair_a))
        np.testing.assert_array_equal(*pair_b)
        actions = np.eye(9)[np.arange(6) % 9]
        a.step_compact(actions)
        b.step_compact(actions)
        np.testing.assert_array_equal(a.env.users_xy, b.env.users_xy)
        self.assertGreater(abs(a.env._last_step_summary['sum_rate_mbps'] - b.env._last_step_summary['sum_rate_mbps']), 1e-6)

    def test_eq19_next_frame_uses_actual_rates_and_present_distance(self):
        env = environment(15, paper_xi=1.3)
        initial = env.reset()
        np.testing.assert_array_equal(initial[:, -16], 0)
        actions = np.eye(9)[np.arange(6) % 9]
        obs, reward, _, _ = env.step(actions)
        m = env.env._last_physical_metrics
        ids = obs[:, -5:].astype(int) - 1
        np.testing.assert_allclose(obs[:, -16], m['rate'] / 1e8, rtol=1e-6)
        np.testing.assert_allclose(obs[:, -15:-10], np.take_along_axis(env.env.distance, ids, axis=1) / 1e3, rtol=1e-6)
        np.testing.assert_allclose(obs[:, -10:-5], m['effective_load'][ids] / 1e8, rtol=1e-6)
        expected = paper_reward(m['rate']/1e6, m['served_by_ap'], env.env.backhaul_caps/1e6,
                                env.env._rate_req_mbps, 1.3, env.env.reward_phi1, env.env.reward_phi2,
                                attempted_rates_mbps=m['rate_pre']/1e6)
        np.testing.assert_allclose(reward[:, 0], expected, rtol=1e-6)

    def test_extra_radio_overheads_and_queues_have_no_effect(self):
        a = environment(15)
        b = environment(15, pilot_symbols=0, max_ap_streams=0, traffic_mbps=0, fronthaul_queue=1,
                        fronthaul_latency_ms=100, ap_phase_std_deg=45, downlink_data_fraction=.01,
                        sinr_gap_db=15, max_se_bps_hz=.1)
        actions = np.eye(9)[np.arange(6) % 9]
        for _ in range(4):
            for m, n in zip(a.step_compact(actions)[:3], b.step_compact(actions)[:3]):
                np.testing.assert_array_equal(m, n)
            metrics = a.env._last_physical_metrics
            np.testing.assert_allclose(metrics['rate_pre'], a.env.bandwidth_hz * np.log2(1 + metrics['sinr']))

