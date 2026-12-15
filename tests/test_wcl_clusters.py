"""Multi-AP pilot geometry with known pilot reuse and no other interferers."""
import unittest

import numpy as np

from scripts.wcl_clusters import (GENERIC, NOISE, OFFSETS, PROPORTIONAL, bounds,
                                  estimate_factor, order, projected, synthetic, theta)
from scripts.wcl_nulling import moments, problem


class ClusterGeometryTests(unittest.TestCase):
    def test_three_user_staircase_and_gain_ratios(self):
        for k in range(3):
            self.assertEqual([order(GENERIC[:l], OFFSETS, k) for l in [1, 2, 3]], [2, 1, 0])
            self.assertEqual([order(PROPORTIONAL[:l], OFFSETS, k) for l in [1, 2, 3]], [2, 2, 2])
            self.assertIsNone(order(PROPORTIONAL, [0, 0, 0], k))
            self.assertEqual(order(GENERIC, [0, 0, 0], k), 0)
        # At a fixed AP set, one target can be distinguishable while the
        # other two have identical relative powers.
        power = [[1, 1, 2], [3, 1, 2]]
        self.assertEqual([order(power, OFFSETS, k) for k in range(3)], [0, 1, 1])

    def test_generic_sizes_and_permutations(self):
        rng = np.random.default_rng(2718)
        for q in range(2, 8):
            for sites in range(1, q+2):
                power = rng.uniform(.1, 1., (sites, q))
                offsets = np.linspace(-1., 1., q)
                for k in range(q):
                    self.assertEqual(order(power, offsets, k), (q-1)//sites)
                np.testing.assert_allclose(
                    bounds(power, 0, .2)['upper'], bounds(power[::-1, ::-1], q-1, .2)['upper'],
                    rtol=1.e-10, atol=1.e-20)

    def test_equal_speed_gain_against_direct_solve(self):
        for t in [1, 4, 16, 64]:
            for power in (GENERIC, PROPORTIONAL):
                scales = []
                for row in power:
                    d = row.sum() + NOISE
                    _, beta, root, target = problem([24]*3, row, NOISE/d, t)
                    r = target[:, 0] / beta[0]
                    scales.append(r @ np.linalg.solve(root @ root.T, r) / d)
                np.testing.assert_allclose(theta(power.sum(1), NOISE, 24, t), scales, rtol=1.e-10)
                y = bounds(power, 1, NOISE, taps=t)
                if power is GENERIC:
                    expected = 1. / np.sum(np.linalg.inv(power)[1]**2 / np.array(scales))
                    self.assertAlmostEqual(y['lower'], 3 * expected)
                    self.assertAlmostEqual(y['upper'], 4 * expected)
                else:
                    self.assertLess(y['upper'], 1.e-24)

    def test_channel_scales_with_gain_and_noise(self):
        speeds = [19., 24., 29.]
        v = GENERIC[1]
        d = v.sum() + NOISE
        f = estimate_factor(speeds, v, NOISE, 32)
        ref = moments(speeds, v, NOISE/d, 32)
        np.testing.assert_allclose(np.sum(f*f, 0), v * [r['estimate_fraction'] for r in ref])
        np.testing.assert_allclose(estimate_factor(speeds, 10*v, 10*NOISE, 32), np.sqrt(10)*f,
                                   rtol=1.e-10, atol=1.e-12)

    def test_projection_orthogonal_collinear_and_unconstrained(self):
        z = np.array([np.eye(3), np.ones((3, 3)), np.diag([1., 0., 0.])], complex)
        z[1, 0, :] = 1j
        y, ranks = projected(z, 0)
        np.testing.assert_allclose(y, [1., 0., 1.], atol=1.e-24)
        np.testing.assert_array_equal(ranks, [2, 1, 0])

    def test_monte_carlo_scaling(self):
        rows, slopes = synthetic(384, 2718, taps=16)
        for item in slopes:
            self.assertAlmostEqual(item['expected'], item['observed'], delta=.04)
        for item in rows:
            if item['spread'] == 0:
                self.assertGreaterEqual(item['retained'], item['same_lower'] - 1.e-10)
                self.assertLessEqual(item['retained'], item['same_upper'] + 1.e-10)

    def test_invalid_cases(self):
        for mat in [[], [[1]], [[1, 0]], [[1, np.nan]]]:
            with self.assertRaises(ValueError):
                bounds(mat, 0, NOISE)
        for keyword in [{'noise': 0}, {'noise': NOISE, 'speed': -1}, {'noise': NOISE, 'taps': 0}]:
            with self.assertRaises(ValueError):
                bounds(GENERIC, 1, **keyword)
        with self.assertRaises(ValueError):
            order(GENERIC, [1, 2], 0)
        with self.assertRaises(ValueError):
            projected(np.ones((3, 3)), 0)


if __name__ == '__main__':
    unittest.main()
