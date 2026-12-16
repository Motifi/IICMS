"""Explicit JT membership on the physical peer-CSI path."""
import unittest

import numpy as np

from envs.env_iicms_mobile import IICMSMobileEnvCore
from scripts.peer_study import build, checked_step


class TestAssociationRadio(unittest.TestCase):
    def setUp(self):
        self.env, _ = build('main', 87501, 'matrix', 20)
        self.addCleanup(self.env.close)
        self.core = self.env.env
        self.radio = self.core._radio
        self.peaks = np.zeros(5)
        self.single = np.eye(self.core.agent_num, self.core.ap_num, dtype=bool)

    def step(self, matrix):
        return checked_step(self.env, matrix, None, self.peaks)

    def test_non_prefix_membership_held_across_reports(self):
        x = self.single.copy()
        ranked = np.argsort(-self.core.decision_link_gain[0])
        x[0] = False
        x[0, ranked[[1, 2, 3, 4, 5, 9]]] = True
        expected = x.copy()
        for _ in range(10):
            m = self.step(x)
            np.testing.assert_array_equal(self.radio.schedule.serving, expected)
            self.assertFalse(self.radio.schedule.protect.any())
            self.assertEqual(m['peer_cb_requests'], 0)
        self.assertGreater(self.core._radio_report.measured_at, 0)
        self.assertAlmostEqual(self.radio.time, .1)
        self.assertGreater(m['rate'][0], 0)
        np.testing.assert_array_equal(m['served_by_ap'][0], expected[0])
        self.assertGreater(m['fronthaul_csi_ul_bits'].sum(), 0)
        self.assertGreater(m['fronthaul_csi_dl_bits'].sum(), 0)
        np.testing.assert_array_equal(x, expected)

    def test_singletons_deliver_without_peer_csi(self):
        self.step(self.single.astype(float))
        m = self.step(self.single)
        self.assertTrue(np.all(m['rate'] > 0))
        self.assertFalse(self.radio.joint_csi)
        self.assertTrue(np.all(m['applied_mode'] == self.core.MODES['JT']))
        self.assertTrue(np.all(m['csi_age_ms'] > 0))
        np.testing.assert_array_equal(m['served_by_ap'], self.single)
        self.assertEqual(m['fronthaul_csi_ul_bits'].sum(), 0)
        self.assertEqual(m['fronthaul_csi_dl_bits'].sum(), 0)
        np.testing.assert_allclose(m['fronthaul_delivered_copies_bits'], m['rate'] * self.core.slot_dt)

    def test_membership_change_charges_control_and_replays_payload(self):
        x = self.single | np.roll(self.single, 1, axis=1)
        y = self.single | np.roll(self.single, 2, axis=1)
        self.step(x.astype(np.uint8))
        before = self.step(x)
        changed = self.step(y)
        self.assertEqual(before['fronthaul_coordination_bits'].sum(), 0)
        self.assertGreater(changed['fronthaul_coordination_bits'].sum(), 0)
        self.assertGreater(changed['fronthaul_current_drop_bits'].sum(), 0)
        np.testing.assert_array_equal(self.radio.payload.serving, y)
        steady = self.step(y)
        unique = steady['rate'] * self.core.slot_dt
        self.assertGreater(unique.sum(), 0)
        np.testing.assert_allclose(steady['fronthaul_delivered_copies_bits'], unique @ y)
        self.assertTrue(np.all(self.peaks <= [self.core.power_w + 1e-6, 4, 1.000001, 1.000001, .001]))

    def test_rejects_invalid_input_before_progress(self):
        empty_row = self.single.copy()
        empty_row[0] = False
        invalid = [self.single.tolist(), self.single[:, :-1], self.single[:-1],
                   self.single.ravel(), empty_row, self.single.astype(str)]
        for value in (np.nan, np.inf, .5, -1, 2):
            matrix = self.single.astype(float)
            matrix[0, 1] = value
            invalid.append(matrix)
        for matrix in invalid:
            with self.assertRaises(ValueError):
                self.step(matrix)
        self.assertEqual(self.core._t, 0)
        self.assertEqual(self.radio.time, 0.)
        self.assertFalse(self.radio.downlink.transmissions)
        self.assertNotIn('deliver', vars(self.radio.payload))
        self.assertEqual(self.core.step_association(self.single)[3], [])

    def test_rejects_legacy_environment(self):
        core = IICMSMobileEnvCore()
        with self.assertRaisesRegex(ValueError, 'physical'):
            core.step_association(np.ones((core.agent_num, core.ap_num)))
        self.assertEqual(core._t, 0)

    def test_matches_native_top_two_request(self):
        reference, _ = build('main', 87501, 'matrix', 20)
        self.addCleanup(reference.close)
        for _ in range(3):
            ranked = reference.env._candidate_ap_order()[:, :2]
            x = np.zeros_like(self.single)
            np.put_along_axis(x, ranked, True, axis=1)
            m = self.step(x)
            native = checked_step(reference, np.zeros(len(x), dtype=int),
                                  np.eye(len(reference.env.action_names)), np.zeros(5))
            for field in ('rate', 'fronthaul_served_bits', 'fronthaul_dl_control_bits',
                          'fronthaul_ul_control_bits', 'fronthaul_queue_bits', 'max_ap_power'):
                np.testing.assert_array_equal(m[field], native[field])
