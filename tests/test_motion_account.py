import unittest

import numpy as np

from envs import physical_downlink as phy
from scripts import motion_account as account
from scripts.peer_control import Window


class BlockAccountingTest(unittest.TestCase):
    def test_keep_budget_and_useless_aps_zero(self):
        mask = np.array([[True, True, False], [True, False, False],
                         [False, False, False]])
        w = (mask * np.sqrt(.2 / mask.sum(0).clip(min=1)))[..., None]
        weights = account.inverse_size(w, mask)
        self.assertAlmostEqual(account.power_check(weights, mask, .2), .2)
        np.testing.assert_allclose(np.abs(weights[..., 0])**2,
                                   [[.2/3, .2, 0.], [.4/3, 0., 0.], [0., 0., 0.]])
        with self.assertRaises(ValueError):
            account.power_check(2 * weights, mask, .2)

    def test_frozen_shadow_arms_are_read_only_and_match_native_rate(self):
        reference = Window('main', 76441, 4)
        self.addCleanup(reference.close)
        probe = Window('main', 76441, 4)
        self.addCleanup(probe.close)
        action = np.tile([0, 8, 4], 10)
        expected = reference.advance(action, 4)
        radio = probe.c._radio
        beams, links = phy.downlink_beams, phy.sparse_links
        with account.collect(radio) as rows:
            actual = probe.advance(action, 4)
        self.assertIs(phy.downlink_beams, beams)
        self.assertIs(phy.sparse_links, links)
        for a, b in zip(expected, actual):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(reference.scenario(), probe.scenario())
        np.testing.assert_array_equal(reference.c._radio.payload.at_radio, radio.payload.at_radio)
        bits = np.stack([r[0] for r in rows])
        self.assertEqual(bits.shape, (4 * radio.blocks, 5, 2))
        self.assertTrue(np.all(bits >= 0))
        self.assertTrue(np.all(bits[:, 0] <= bits[:, 1]))
        self.assertGreater(bits[:, 0, 0].sum(), 0)
        self.assertAlmostEqual(bits[:, 0].sum() / (.04 * 1e6), actual[0].sum())

    def test_no_jt_no_cb_identity(self):
        sim = Window('main', 76441, 2)
        self.addCleanup(sim.close)
        with account.collect(sim.c._radio) as rows:
            sim.advance(np.full(30, 8), 2)
        bits = np.stack([r[0] for r in rows])
        for k in (2, 3, 4):
            np.testing.assert_allclose(bits[:, k], bits[:, 0], rtol=1e-12, atol=1e-7)
        self.assertEqual(bits[:, :, 0].sum(), 0.)
