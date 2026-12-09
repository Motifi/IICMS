from argparse import Namespace
import unittest

import numpy as np

from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from envs.fronthaul import ControlLink, PayloadQueues
from envs.physical_downlink import (
    PhysicalDownlink, PhysicalParameters, Schedule, admit_streams, downlink_beams, downlink_links,
)
from evaluate_iicms import resolve_fixed_action
from utils.channel_api import DopplerFading, SpatialShadow, three_slope_gain


def make_schedule(first_mode: int, second_mode: int = 2) -> Schedule:
    clusters = [
        np.array([0] if first_mode == 2 else [0, 1]),
        np.array([1] if second_mode == 2 else [1, 0]),
    ]
    return Schedule.from_clusters(np.array([first_mode, second_mode]), clusters, 2)


def make_radio(latency_ms=0.0, capacity_bps=1e9, retain=True) -> PhysicalDownlink:
    params = PhysicalParameters(
        radio_block_ms=2, fronthaul_latency_ms=latency_ms, processing_ms=0,
        ap_phase_std_deg=0.0, traffic_mbps=35.0,
    )
    return PhysicalDownlink(
        params, np.full(2, capacity_bps), 4, np.full(2, 15.0), 1.9,
        20e6, 0.2, 0.04, retain, 0.2, True, make_schedule(2), np.random.default_rng(157),
    )


class PhysicalRadioTest(unittest.TestCase):
    def test_reused_pilot_sum_matches_dense_assignment_for_a_partial_group(self):
        params = PhysicalParameters(pilot_symbols=2)
        serving = Schedule.from_clusters(np.full(5, 2), [[0]] * 5, 1)
        radio = PhysicalDownlink(params, [600e6], 4, np.zeros(5), 1.9, 20e6, 0.2, 0.05,
                                 True, 0.5, True, serving, np.random.default_rng(781))
        rng = np.random.default_rng(77)
        shape = (3, 5, 1, 4)
        channel = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
        beta = rng.uniform(1e-12, 1e-8, shape[:-1])
        noise_var = radio.noise / (params.pilot_symbols * params.pilot_power_w)
        reference_rng = np.random.default_rng()
        reference_rng.bit_generator.state = radio.rng.bit_generator.state
        noise_shape = (3, 2, 1, 4)
        noise = (reference_rng.standard_normal(noise_shape) + 1j * reference_rng.standard_normal(noise_shape)) * np.sqrt(noise_var / 2)
        assignment = radio.pilot_assignment
        groups = assignment.argmax(axis=1)
        signal = np.einsum('kg,tkma->tgma', assignment, channel) + noise
        gain = beta / (np.einsum('kg,tkm->tgm', assignment, beta) + noise_var)[:, groups]
        estimate, error = radio._pilots(channel, beta)
        np.testing.assert_array_equal(estimate, (gain[..., None] * signal[:, groups]).astype(np.complex64))
        np.testing.assert_array_equal(error, beta * (1.0 - gain))

    def test_joint_admission_is_atomic_and_rotates_through_saturated_ues(self):
        serving = np.array([[1, 0], [1, 1], [0, 1]], dtype=bool)
        eligible = np.ones(3, dtype=bool)
        for first, expected in enumerate(([1, 0, 1], [0, 1, 0], [1, 0, 1])):
            admitted = admit_streams(serving, eligible, 1, first)
            np.testing.assert_array_equal(admitted, expected)
            self.assertTrue(np.all(serving[admitted].sum(axis=0) <= 1))

    def test_rate_mapping_and_resource_fraction(self):
        params = PhysicalParameters(sinr_gap_db=10, max_se_bps_hz=2)
        np.testing.assert_allclose(params.spectral_efficiency(np.array([0, 10, 1000])), [0, 1, 2])
        shannon = PhysicalParameters(rate_mapping='shannon', downlink_data_fraction=1)
        np.testing.assert_allclose(shannon.spectral_efficiency(np.array([0, 1, 15])), [0, 1, 4])
        for settings in ({'downlink_data_fraction': 0}, {'max_ap_streams': 0}, {'rate_mapping': 'unknown'}):
            with self.assertRaises(ValueError):
                PhysicalParameters(**settings)

    def test_one_stream_joint_schedule_charges_actual_copies_and_power(self):
        schedule = make_schedule(0, 0)
        params = PhysicalParameters(max_ap_streams=1, fronthaul_latency_ms=0, processing_ms=0)
        radio = PhysicalDownlink(params, np.full(2, 600e6), 4, np.zeros(2), 1.9, 20e6,
                                 0.2, 0.05, True, 0.5, True, schedule, np.random.default_rng(781))
        beta = np.full((2, 2), 1e-8)
        result = radio.advance(schedule, beta, beta)
        np.testing.assert_array_equal(result['max_ap_streams'], [1, 1])
        np.testing.assert_allclose(result['serving_fraction'], 0.5)
        self.assertTrue(np.all(result['rate'] > 0))
        np.testing.assert_allclose(result['fronthaul_delivered_copies_bits'], result['rate'].sum() * radio.step_s)
        self.assertTrue(np.all(result['max_ap_power'] <= radio.power + 1e-6))

    def test_cb_can_help_its_target_and_reduce_the_total(self):
        serving = np.eye(2, dtype=bool)
        protected = np.array([[False, True], [False, False]])
        for alignment, expect_sum_gain in ((0.25, True), (0.95, False)):
            h = np.zeros((2, 2, 4), dtype=complex)
            h[0, 0, 0] = np.sqrt(0.4)
            h[1, 0, 0] = np.sqrt(0.02)
            h[1, 1, 0] = 1.0
            h[0, 1, :2] = np.sqrt([alignment, 1.0 - alignment])
            error = np.zeros((2, 2))
            nc = downlink_beams(h, error, serving, np.zeros_like(protected), {}, 1.0, 0.1)
            cb = downlink_beams(h, error, serving, protected, {}, 1.0, 0.1)
            _, nc_interference, nc_sinr, _ = downlink_links(h, nc, 0.1, 'coherent')
            _, cb_interference, cb_sinr, _ = downlink_links(h, cb, 0.1, 'coherent')
            self.assertLess(cb_interference[0], nc_interference[0])
            self.assertLess(cb_sinr[1], nc_sinr[1])
            self.assertEqual(np.log2(1 + cb_sinr).sum() > np.log2(1 + nc_sinr).sum(), expect_sum_gain)
            np.testing.assert_allclose((np.abs(cb) ** 2).sum(axis=(0, 2)), [1.0, 1.0])

    def test_idle_ap_does_not_interfere_and_phase_combining_is_explicit(self):
        channel = np.array([[[1.0, 0], [-1.0, 0]]], dtype=complex)
        beam = np.array([[[1.0, 0], [1.0, 0]]], dtype=complex)
        coherent, interference, _, _ = downlink_links(channel, beam, 0.1, 'coherent')
        power, _, _, _ = downlink_links(channel, beam, 0.1, 'power')
        np.testing.assert_array_equal(coherent, [0.0])
        np.testing.assert_array_equal(interference, [0.0])
        np.testing.assert_array_equal(power, [2.0])
        beam[:, 1] = 0
        solo, interference, _, _ = downlink_links(channel, beam, 0.1, 'coherent')
        np.testing.assert_array_equal(solo, [1.0])
        np.testing.assert_array_equal(interference, [0.0])

    def test_channel_geometry_and_doppler(self):
        for boundary in (10.0, 50.0):
            gain = three_slope_gain(np.array([boundary - 1e-5, boundary, boundary + 1e-5]), 1.9)
            self.assertTrue(np.all(np.diff(gain) <= 1e-16))
            np.testing.assert_allclose(gain, gain[1], rtol=4e-6)
        shadow = SpatialShadow(np.random.default_rng(5), 2, 8.0, 50.0)
        xy = np.array([[10.0, 15.0]])
        nearby = shadow.gain(xy + 1e-6)
        np.testing.assert_allclose(shadow.gain(xy), nearby, rtol=1e-6)
        fading = DopplerFading(np.random.default_rng(5), (2, 2, 4), np.array([0.0, 15.0]), 1.9)
        channel = fading.sample(np.array([0.0, 0.004026]))
        np.testing.assert_array_equal(channel[0, 0], channel[1, 0])
        self.assertLess(abs(fading.correlation(np.full((2, 1), 0.004026))[1, 0]), 0.005)

    def test_jt_age_increases_when_remote_csi_is_delayed(self):
        beta = np.array([[2e-8, 9e-9], [9e-9, 2e-8]])
        ages = []
        for latency in (0.05, 2.0):
            radio = make_radio(latency)
            metrics = radio.advance(make_schedule(0, 0), beta, beta)
            self.assertGreater(metrics['transmitting_mode_shares'][:, 0].sum(), 0.5)
            ages.append(float(np.percentile(metrics['csi_age_samples_ms'], 95)))
        self.assertGreater(ages[1], ages[0] + 1)

    def test_cb_protection_requires_a_local_beam_to_adjust(self):
        beta = np.array([[2e-8, 9e-9], [8e-9, 2e-8]])
        local = make_radio().advance(make_schedule(1, 2), beta, beta)
        joint = make_radio().advance(make_schedule(1, 0), beta, beta)
        self.assertGreater(local['cb_active_fraction'][0], 0.8)
        self.assertGreater(joint['transmitting_mode_shares'][0, 1], 0.8)
        self.assertGreater(joint['transmitting_mode_shares'][1, 0], 0.8)
        self.assertEqual(joint['cb_active_fraction'][0], 0.0)

    def test_physical_observation_waits_for_telemetry(self):
        env = IICMSMobileDiscreteActionEnv()
        env.configure(Namespace(
            radio_model='physical', num_aps=2, num_agents=2, antennas_per_ap=4,
            cluster_sizes='2', slot_dt=0.02, radio_block_ms=2, seed=781,
            csi_aging=1, obs_include_xy=1, obs_frames=2,
        ))
        obs = env.reset()
        self.assertGreater(np.count_nonzero(obs), 0)
        initial_gain = env.env.decision_link_gain.copy()
        action_name, action_id = resolve_fixed_action(env, 'CB_L2_S00')
        self.assertEqual(action_name, 'CB_L2')
        action = np.tile(np.eye(env.joint_num_actions)[action_id], (2, 1))
        env.step(action)
        np.testing.assert_array_equal(env.env.decision_link_gain, initial_gain)
        self.assertFalse(np.array_equal(env.env.mu, initial_gain))
        previous_gain = env.env.mu.copy()
        env.step(action)
        np.testing.assert_array_equal(env.env.decision_link_gain, previous_gain)


class PhysicalTransportTest(unittest.TestCase):
    def test_control_serialization_and_missed_deadline(self):
        link = ControlLink(np.array([100.0, 0.0]))
        ready = link.send(np.array([20.0, 1.0]), 0, 1, 'coordination')
        np.testing.assert_allclose(ready, [0.2, np.inf])
        self.assertTrue(np.isinf(link.send(np.array([100.0, 0.0]), 0.1, 0.4, 'expired')[0]))
        ready = link.send(np.array([20.0, 0.0]), 0.1, 1, 'csi')
        self.assertAlmostEqual(ready[0], 0.4)
        np.testing.assert_allclose(link.usage(np.array([0.0, 0.3, 1.0])), [[30.0, 0.0], [10.0, 0.0]])
        np.testing.assert_allclose(link.usage(np.array([0.0, 1.0]), 'expired'), [[0.0, 0.0]])

    def test_jt_payload_is_delivered_once_after_both_aps_receive_it(self):
        queue = PayloadQueues(1, np.array([100.0, 100.0]), 1.0, True)
        queue.reconfigure(np.array([[True, True]]))
        queue.send(np.array([30.0]), np.array([30.0, 0.0]))
        np.testing.assert_array_equal(queue.deliver(np.array([100.0])), [0.0])
        queue.send(np.array([0.0]), np.array([0.0, 30.0]))
        np.testing.assert_array_equal(queue.deliver(np.array([100.0])), [30.0])
        np.testing.assert_array_equal(queue.buffered_by_ap, [0.0, 0.0])

    def test_handover_preserves_ready_data_and_replays_only_to_the_new_ap(self):
        queue = PayloadQueues(1, np.full(3, 100.0), 1.0, True)
        queue.reconfigure(np.array([[True, True, False]]))
        queue.send(np.array([30.0]), np.array([30.0, 30.0, 0.0]))
        replay = queue.reconfigure(np.array([[False, True, True]]))
        np.testing.assert_array_equal(replay, [0.0, 0.0, 30.0])
        np.testing.assert_array_equal(queue.at_radio, [[0.0, 30.0, 0.0]])
        np.testing.assert_array_equal(queue.discarded, [30.0, 0.0, 0.0])
        queue.send(np.array([0.0]), np.array([0.0, 0.0, 30.0]))
        np.testing.assert_array_equal(queue.deliver(np.array([100.0])), [30.0])

    def test_backhaul_accounting_includes_signaling_and_route_changes(self):
        beta = np.array([[2e-8, 8e-9], [8e-9, 2e-8]])
        radio = make_radio(0.5, capacity_bps=80e6)
        results = []
        for mode in (2, 1, 0, 2):
            metrics = radio.advance(make_schedule(mode, mode), beta, beta)
            results.append(metrics)
            dl_used = metrics['fronthaul_served_bits'] + metrics['fronthaul_dl_control_bits']
            self.assertTrue(np.all(dl_used <= metrics['fronthaul_service_capacity_bits'] + 1e-7))
            self.assertTrue(np.all(metrics['fronthaul_ul_control_bits'] <= metrics['fronthaul_ul_service_capacity_bits'] + 1e-7))
            credits = metrics['fronthaul_arrival_bits'] + metrics['fronthaul_buffered_before_bits']
            accounted = metrics['fronthaul_delivered_copies_bits'] + metrics['fronthaul_current_drop_bits'] + metrics['fronthaul_queue_bits']
            np.testing.assert_allclose(credits, accounted, atol=1e-7)
            self.assertTrue(np.all(metrics['max_ap_power'] <= 0.2 + 1e-6))
        self.assertAlmostEqual(results[0]['fronthaul_arrival_bits'].sum(), results[1]['fronthaul_arrival_bits'].sum())
        self.assertGreater(results[1]['fronthaul_coordination_bits'].sum(), 0)
        self.assertEqual(results[1]['fronthaul_csi_ul_bits'].sum(), 0)
        self.assertGreater(results[2]['fronthaul_arrival_bits'].sum(), results[1]['fronthaul_arrival_bits'].sum())
        self.assertGreater(results[2]['fronthaul_csi_ul_bits'].sum(), 0)


if __name__ == '__main__':
    unittest.main()
