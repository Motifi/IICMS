"""Downlink burst timing and accounting for explicit JT serving sets."""
import argparse
import unittest

import numpy as np

from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from envs.physical_downlink import PhysicalDownlink, PhysicalParameters, Schedule
from scripts.peer_control import settings
from scripts.peer_study import checked_step


BLOCK_MS = 2.5
DATA_MS = BLOCK_MS - 10 * .0357
READY_MS = DATA_MS * .25
MEAN_AGE_MS = READY_MS + DATA_MS * .75 / 2


def parameters(**changes):
    return PhysicalParameters(**(dict(
        initial_singleton_jt=True, jt_burst_samples=2, radio_block_ms=BLOCK_MS,
        downlink_data_fraction=.75, pilot_symbols=10, pilot_symbol_us=35.7,
        csi_precoder='stale', peer_csi='matrix', peer_equal_power=1,
        fronthaul_latency_ms=.1, processing_ms=.15, traffic_mbps=80,
    ) | changes))


def one_block_radio(clusters=((0, 1), (2,)), capacities=(200e6,) * 3, aging=True,
                    antennas=4, **changes):
    """Start with applied clusters, so the first block has no handover delay."""
    users = len(clusters)
    schedule = Schedule.from_clusters(np.zeros(users, dtype=int), clusters, len(capacities))
    radio = PhysicalDownlink(parameters(**changes), np.array(capacities), antennas,
                             np.full(users, 15.), 1.9, 20e6, .2, BLOCK_MS / 1000,
                             True, .1, aging, schedule, np.random.default_rng(640282))
    beta = np.full(schedule.serving.shape, 1e-9)
    return radio, beta


class TestAssociationBurst(unittest.TestCase):
    def test_shared_csi_must_arrive_by_start_of_burst(self):
        # Two UEs and four antennas give a 48-byte matrix message each way.
        # Check either side of the deadline as well as after the data midpoint.
        exchange_ms = 2 * 48 * 8 / 200e6 * 1000 + .15
        for delay in (READY_MS - .001, READY_MS + .001, MEAN_AGE_MS + .1):
            with self.subTest(arrival_ms=delay):
                r, beta = one_block_radio(fronthaul_latency_ms=(delay - exchange_ms) / 2)
                first = r.advance(r.schedule, beta, beta)
                self.assertAlmostEqual(r.ready_s * 1000, READY_MS)
                self.assertAlmostEqual((r.joint_csi[0].ready[0] - r.pilot_s) * 1000, delay)
                late = delay > READY_MS
                np.testing.assert_array_equal(first['inactive_blocks'], [0, int(late), 0])
                self.assertEqual(first['older_pilot_blocks'], 0)
                self.assertEqual(first['rate'][0] > 0, not late)
                self.assertGreater(first['rate'][1], 0)
                np.testing.assert_allclose(first['csi_age_ms'], [0 if late else MEAN_AGE_MS,
                                                               MEAN_AGE_MS])
                second = r.advance(r.schedule, beta, beta)
                self.assertTrue((second['rate'] > 0).all())
                self.assertEqual(second['older_pilot_blocks'], int(late))
                expected = [MEAN_AGE_MS + BLOCK_MS * late, MEAN_AGE_MS]
                for key in ('csi_age_ms', 'csi_age_samples_ms'):
                    np.testing.assert_allclose(second[key], expected)

    def test_expired_report_cannot_rescue_late_joint_stream(self):
        # Exchange completes within 2.9 ms, but the next deadline is 3.036 ms
        # after this pilot. Only the local UE can transmit.
        r, beta = one_block_radio(fronthaul_latency_ms=.25, csi_max_age_ms=2.9)
        for _ in range(3):
            m = r.advance(r.schedule, beta, beta)
            np.testing.assert_array_equal(m['inactive_blocks'], [0, 1, 0])
            self.assertEqual(m['older_pilot_blocks'], 0)
            np.testing.assert_allclose(m['csi_age_samples_ms'], [MEAN_AGE_MS])
            self.assertEqual(m['rate'][0], 0)
            self.assertGreater(m['rate'][1], 0)

    def test_integrate_rate_before_clipping_to_ready_bits(self):
        # A scalar beam always has full power. Give the two data instants
        # different channel strengths to distinguish E[log] from log(E).
        r, beta = one_block_radio([(0,)], (200e6,), antennas=1,
                                  fronthaul_buffer_mbit=.01, ap_phase_std_deg=0)
        ratios = np.array([.1, 20.])

        def sample(times):
            t = r.pilot_s + r.ready_s + r.offsets
            np.testing.assert_allclose(times, np.r_[r.pilot_s, t])
            values = np.sqrt(np.r_[1., ratios] * r.noise / (r.power * beta[0, 0]))
            return values.astype(np.complex64)[:, None, None, None]

        r.fading.sample = sample
        m = r.advance(r.schedule, beta, beta)
        se = np.log2(1 + ratios / 10 ** .3).mean()
        np.testing.assert_allclose(m['rate_pre'], r.bandwidth * r.burst_s / r.step_s * se, rtol=2e-6)
        np.testing.assert_allclose(m['rate'] * r.step_s, 10_000.)

    def test_four_disjoint_activity_categories(self):
        # Five users compete for four streams, one waits for peer CSI, and
        # a disconnected AP cannot prefetch anything for its sole user.
        r, beta = one_block_radio([(0,)] * 5 + [(1, 2), (3,)],
                                  (200e6, 200e6, 200e6, 0.), fronthaul_latency_ms=.25)
        for i in range(2):
            m = r.advance(r.schedule, beta, beta)
            np.testing.assert_array_equal(m['inactive_blocks'], [1, 1 - i, 1])
            active = m['transmitting_mode_shares'][:, 0].sum() * r.blocks
            self.assertEqual(active + m['inactive_blocks'].sum(), len(beta) * r.blocks)
            self.assertEqual(len(m['csi_age_samples_ms']), active)
            self.assertEqual(m['older_pilot_blocks'], i)
            self.assertEqual(m['max_ap_streams'][0], 4)

    def test_static_channel_agrees_across_quadrature_orders(self):
        reference = None
        for order in (1, 2, 4):
            cfg = settings('main', 640280, 30)
            cfg.update(initial_singleton_jt=True, csi_precoder='stale', ue_speed=0.,
                       jt_burst_samples=order, fronthaul_latency_ms=.1,
                       backhaul_lo=200e6, backhaul_hi=200e6)
            env = IICMSMobileDiscreteActionEnv()
            self.addCleanup(env.close)
            env.configure(argparse.Namespace(**cfg))
            env.seed(640282)
            env.reset()
            r = env.env._radio
            self.assertEqual(len(r.weights), order)
            self.assertTrue(np.all((r.offsets > 0) & (r.offsets < r.burst_s)))
            for p in range(2 * order):
                self.assertAlmostEqual(r.weights @ (r.offsets / r.burst_s) ** p, 1 / (p + 1))
            x = np.eye(env.env.agent_num, env.env.ap_num, dtype=bool)
            x[::2] |= np.roll(x[::2], 1, axis=1)
            peaks = np.zeros(5)
            trace = [checked_step(env, x, None, peaks) for _ in range(3)]
            if reference is None:
                reference = trace
            for m, ref in zip(trace, reference):
                self.assertGreater(m['rate'].sum(), 0)
                for field in ('rate_pre', 'rate', 'fronthaul_delivered_copies_bits',
                              'csi_age_ms', 'inactive_blocks', 'older_pilot_blocks'):
                    np.testing.assert_allclose(m[field], ref[field], rtol=2e-6, atol=1e-7)

    def test_invalid_configuration(self):
        for changes in (dict(jt_burst_samples=3), dict(jt_burst_samples=-1),
                        dict(jt_burst_samples=True), dict(jt_burst_samples=1.),
                        dict(fronthaul_buffer_mbit=0),
                        dict(csi_precoder='predict'), dict(jt_combining='power'),
                        dict(peer_csi='pilot'), dict(initial_singleton_jt=False)):
            with self.subTest(**changes), self.assertRaises(ValueError):
                parameters(**changes)
        with self.assertRaises(ValueError):
            one_block_radio(aging=False)
        r, beta = one_block_radio()
        other_mode = Schedule.from_clusters([2, 2], [[0], [2]], 3)
        with self.assertRaises(ValueError):
            r.advance(other_mode, beta, beta)
        self.assertEqual(r.time, 0)

    def test_legacy_mode_keeps_midpoint_and_diagnostics(self):
        r, beta = one_block_radio(jt_burst_samples=0)
        m = r.advance(r.schedule, beta, beta)
        self.assertAlmostEqual(r.ready_s * 1000, DATA_MS / 2)
        np.testing.assert_allclose(m['csi_age_ms'], DATA_MS / 2)
        self.assertNotIn('inactive_blocks', m)
        self.assertNotIn('older_pilot_blocks', m)
