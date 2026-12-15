"""Unilateral request changes are paired within a deployment history."""
import unittest

import numpy as np

from scripts.wcl_branches import (ALTERNATIVES, check_record, fraction, indices,
                                  measures, score, summary)


class BranchTests(unittest.TestCase):
    def test_real_copilots_and_gain_order(self):
        x = np.random.default_rng(345).uniform(.1, 2., (30, 30))
        x[0, [8, 9, 11]] = [6., 5., 4.]
        x[10] = 2*x[0]
        aps, users, scores = score(x, 15)
        np.testing.assert_array_equal(aps[0], [8, 9, 11])
        np.testing.assert_array_equal(users[[0, 10, 21]], [[0, 10, 20], [10, 20, 0], [21, 1, 11]])
        self.assertLess(max(scores[0], scores[10]), 1.e-22)
        self.assertTrue(np.all((scores >= 0) & (scores <= 1.)))

    def test_joint_projection_uses_both_site_and_antenna_axes(self):
        a = np.zeros((40, 30, 3, 3, 4), dtype=complex)
        # First half of the blocks are orthogonal across sites. In the
        # second half the target doubles and aligns with pilot partner 1.
        a[:, :, 0, 0, 0] = 1.
        a[:, :, 1, 1, 0] = 1j
        a[:, :, 2, 2, 0] = -1.
        np.testing.assert_allclose(fraction(a), 1.)
        a[20:, :, 0, 0, 0] = 0.
        a[20:, :, 1, 0, 0] = 2.
        np.testing.assert_allclose(fraction(a), .2)
        with self.assertRaises(ValueError):
            fraction(a[:-1])

    def test_unilateral_contrasts_are_not_joint_gains(self):
        chosen = indices(np.tile(ALTERNATIVES, 10))
        rates = np.zeros((30, 3, 30))
        for k in range(30):
            rates[k, 2, k] = 4.
            rates[k, 1, (k+1) % 30] = 1.
        loads = np.zeros((30, 3, 4))
        loads[:, 2, :] = [10., 1., 4., 6.]
        z = dict(rates=rates, loads=loads, score=np.full(30, .3), retained=np.full(30, .24))
        y = measures(z, chosen)
        for key, value in [('own_3v2', 4.), ('rest_3v2', -1.), ('system_3v2', 3.), ('dl_3v2', 11.)]:
            np.testing.assert_array_equal(y[key], np.full(30, value))
        np.testing.assert_array_equal(y['best_minus_graph'], np.tile([4., 3., 0.], 10))
        np.testing.assert_array_equal(y['graph_minus_NC'], np.tile([0., 1., 4.], 10))

    def test_layout_resampling_preserves_all_users_and_speeds(self):
        cfg = dict(layouts=[10, 20], speeds=[15, 30], threshold=.5, bootstrap_seed=5, bootstrap=200)
        data = {}
        for layout in cfg['layouts']:
            for speed in cfg['speeds']:
                data[layout, speed] = dict(score=np.r_[np.zeros(layout), np.ones(30-layout)],
                                           rate=np.full(30, layout+speed))
        rows = summary(data, cfg)
        sub = {r['group']: r for r in rows if r['metric'] == 'rate' and r['speed'] == 'mean'}
        self.assertEqual(sub['all']['count'], 120)
        self.assertAlmostEqual(sub['all']['value'], 37.5)
        self.assertAlmostEqual(sub['high_minus_low']['value'], -10/3)
        self.assertAlmostEqual(sub['high_minus_low']['lo'], -10/3)
        self.assertAlmostEqual(sub['high_minus_low']['hi'], 0.)

    def test_modified_reference_is_detected(self):
        rng = np.random.default_rng(7)
        gain = rng.random((30, 30))
        aps, users, scores = score(gain, 30)
        raw = rng.standard_normal((40, 30, 3, 3, 4))
        z = dict(gain=gain, aps=aps, users=users, score=scores, raw=raw, retained=fraction(raw),
                 rates=np.ones((30, 3, 30)), loads=np.ones((30, 3, 4)), history=np.zeros((5, 30)),
                 layout=6, mask=7, speed=30, actions=np.zeros(30, int), peaks=np.zeros(5))
        np.testing.assert_array_equal(check_record(z, 6, 30, 7), np.ones(30))
        z['rates'][0, 1, 1] = .82
        with self.assertRaises(ValueError):
            check_record(z, 6, 30, 7)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            score(np.zeros((30, 30)), 30)
        with self.assertRaises(ValueError):
            indices(np.array([7]*30))
        with self.assertRaises(ValueError):
            fraction(np.zeros((40, 30, 3, 3, 4)))


if __name__ == '__main__':
    unittest.main()
