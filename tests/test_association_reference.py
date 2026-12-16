"""Static CAPA paper check, independent of the mobile radio and channel draws."""
import unittest

import numpy as np

from scripts import association_reference as ref


class TestAssociationReference(unittest.TestCase):
    def test_wrap_and_height(self):
        users = np.array([[999., 998.]])
        aps = np.array([[2., 2.], [999., 998.]])
        gain = ref.large_scale_gain(users, aps, np.zeros((1, 2)))
        expected_db = -30.5 - 36.7 * np.log10([np.sqrt(125), 10.])
        np.testing.assert_allclose(10 * np.log10(gain[0]), expected_db)

    def test_shadow_correlation_is_between_users(self):
        # Wrapped horizontal distance of 9 m gives correlation 1/2.
        users = np.array([[998., 1.], [7., 1.]])
        sites = np.array([[10., 20.], [30., 40.]])
        base = ref.large_scale_gain(users, sites, np.zeros((2, 2)))
        gain = ref.large_scale_gain(users, sites, np.eye(2))
        shadow = 10 * np.log10(gain / base)
        np.testing.assert_allclose(shadow @ shadow.T, [[16., 8.], [8., 16.]])

    def test_unserved_users_stay_in_all_denominators(self):
        gain = np.array([[3., 1.], [1., 1.]])
        mask = np.array([[True, False], [False, False]])
        self.assertEqual(ref.measure(gain, mask, .75), (.5, .375, .5, 1))
        with self.assertRaisesRegex(ValueError, 'capacity'):
            ref.measure(np.ones((6, 1)), np.ones((6, 1), bool), .75)
        with self.assertRaisesRegex(ValueError, 'boolean'):
            ref.measure(gain, mask.astype(int), .75)

    def test_layout_uncertainty_and_approximate_paper_values(self):
        rows = [(3., .8, .9, 1), (5., .9, 1., 0)]
        result = ref.aggregate(rows, .8)
        np.testing.assert_allclose(result['ci95'], [4.-1.959964, 4.+1.959964])
        self.assertAlmostEqual(result['difference'], .1)
        self.assertEqual(ref.aggregate(rows, .99)['difference'], -8.5)
        self.assertNotIn('paper_approx', ref.aggregate(rows, .97))
        self.assertEqual(result['unserved_ue_rows'], 1)

    def test_paired_layouts_and_seed_replay(self):
        seen = []

        def capture(gain, capacity, theta):
            self.assertEqual(capacity, 5)
            self.assertEqual(gain.shape, (20, 50))
            self.assertTrue(np.all(gain > 0))
            seen.append((gain, theta))
            return np.eye(*gain.shape, dtype=bool)

        first = ref.simulate(capture, 2, 640223)
        expected = (.8, .85, .9, .95, .97, .99)
        self.assertEqual([x[1] for x in seen], list(expected) * 2)
        self.assertTrue(all(x[0] is seen[0][0] for x in seen[:6]))
        self.assertFalse(np.array_equal(seen[0][0], seen[6][0]))
        self.assertEqual(first, ref.simulate(capture, 2, 640223))
        self.assertEqual(first['ue_rows_per_theta'], 40)
        with self.assertRaisesRegex(ValueError, 'two'):
            ref.simulate(capture, 1, 640223)

    def test_first_layout_against_scalar_replay(self):
        from utils.association import capa

        gain = ref.sample_layout(np.random.default_rng(640223))
        # Independent scalar application of Alg. 1 on this fixed layout.
        links = [capa(gain, ref.CAPACITY, t).sum() for t in ref.THETAS]
        self.assertEqual(links, [60, 76, 101, 170, 250, 250])
