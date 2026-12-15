"""The co-pilot nulling calculation is independent of throughput evaluation."""
import unittest
import numpy as np

from scripts.wcl_geometry import stationary
from scripts.wcl_nulling import leading, moments, monte_carlo, problem


class NullingTests(unittest.TestCase):
    def test_proportional_estimates_and_duplicate_speeds(self):
        for y in moments([15, 15, 15], [3, 1, 2]):
            self.assertEqual((y['other_rank'], y['null_dim']), (1, 3))
            self.assertLess(y['retained'], 1.e-22)
            self.assertAlmostEqual(y['actual'], y['nmse'])
        a, b, c = moments([15, 15, 30], [2, 1, 1])
        self.assertLess(max(a['projected'], b['projected']), 1.e-22)
        self.assertEqual(c['null_dim'], 3)
        self.assertGreater(c['projected'], 0.)

    def test_short_history_and_small_array(self):
        for length in (1, 2):
            for y in moments([18, 24, 30], [1, 1, 1], taps=length):
                self.assertEqual(y['other_rank'], length)
                self.assertLess(y['projected'], 1.e-22)
        for m in (1, 2):
            for y in moments([18, 24, 30], [1, 1, 1], antennas=m):
                self.assertEqual((y['null_dim'], y['actual']), (0, 0.))

    def test_covariance_and_schur_complement(self):
        # Compare against a separate Gram-matrix calculation at full rank.
        for p in ([1, 1, 1], [8, 1.5, .5]):
            speeds = [18, 24, 30]
            v, beta, root, target = problem(speeds, p, .03, 64)
            gram = target.T @ np.linalg.solve(root @ root.T, target)
            expected = 2 / np.diag(np.linalg.inv(gram)) / beta
            out = moments(v, p)
            np.testing.assert_allclose([x['projected'] for x in out], expected, rtol=1.e-10)
            np.testing.assert_allclose([x['nmse'] for x in out],
                                       stationary(v, p, .03)['mixture'], rtol=1.e-10)

    def test_history_at_fixed_full_rank(self):
        y = np.array([[x['projected'] for x in moments([9, 12, 15], [2, 1, 3], taps=n)]
                      for n in [3, 4, 8, 16, 32, 64, 192]])
        self.assertTrue((np.diff(y, axis=0) >= -1.e-12).all())

    def test_small_separation_exponent_and_leading_coefficient(self):
        for users in [2, 3, 4]:
            offsets = np.linspace(-1, 1, users)
            power = np.ones(users)
            exp = 2 * (users - 1)
            a = leading(24, offsets, power)
            for spread in (5.e-5, 1.e-4):
                speed = 24 * (1 + spread * offsets)
                measured = [x['projected'] for x in moments(speed, power)]
                np.testing.assert_allclose(measured, a * spread**exp, rtol=.01, atol=0.)

    def test_direct_noisy_pilot_simulation(self):
        for v in ([15, 15, 15], [18, 24, 30]):
            rows = monte_carlo(v, [8, 1.5, .5], .03, 16, 4, 2048, 900)
            self.assertEqual(len(rows), 12)
            for x in rows:
                self.assertLess(x['error'], 6 * x['stderr'] + 1.e-9)

    def test_bad_arguments(self):
        for v, p in [([3], [1]), ([3, 4], [1]), ([1, -1], [1, 2]), ([1, 2], [2, 0])]:
            with self.assertRaises(ValueError):
                moments(v, p)
        for kwargs in ({'taps': 0}, {'antennas': 0}, {'noise': 0}, {'noise': 1}):
            with self.assertRaises(ValueError):
                moments([10, 12], [1, 1], **kwargs)
        with self.assertRaises(ValueError):
            leading(24, [0, 0, 1], [1, 1, 1])


if __name__ == '__main__':
    unittest.main()
