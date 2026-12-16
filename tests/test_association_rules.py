import unittest
import numpy as np

from scripts.association_study import PLAN, select
from utils.association import (capa, cover_unserved, fairdiff, geographical_groups,
                               hybrid_ua, strongest)
from utils.association_priority import restricted


class TestAssociationRules(unittest.TestCase):
    def test_capa_uses_relative_gain_and_refills(self):
        # UE0 has the strongest absolute link to AP0, but UE1 needs it more.
        g = np.array([[100., 90., 10.], [9., .5, .5]])
        np.testing.assert_array_equal(capa(g, 1, .8), [[0, 1, 1], [1, 0, 0]])
        np.testing.assert_array_equal(capa(g * [[1.], [50.]], 1, .8), capa(g, 1, .8))

    def test_capa_raw_omission_and_explicit_repair(self):
        g = np.array([[6., 4.], [4., 6.]])
        raw = np.array([[1, 1], [0, 0]], dtype=bool)
        np.testing.assert_array_equal(cover_unserved(raw, g, 1), np.eye(2, dtype=bool))
        self.assertFalse(raw[1].any())
        with self.assertRaises(ValueError):
            cover_unserved(np.array([[True], [False]]), g[:, :1], 1)

    def test_hybrid_uses_group_total_and_keeps_cutoff_ties(self):
        groups = np.repeat(np.arange(4), 2)
        # Only the top two groups can serve UE0. AP4 is stronger than AP1.
        g = np.array([[10., 3., 8., 4., 5., .1, 1., 1.],
                      [1., 1., 1., 1., 1., 1., 1., 1.]])
        result = hybrid_ua(g, groups, theta=.85)
        np.testing.assert_array_equal(result[0], [1, 0, 1, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(result[1], [1, 1, 1, 1, 0, 0, 0, 0])
        self.assertFalse(np.array_equal(result[0], strongest(g, 3)[0]))

    def test_hybrid_center_and_groups(self):
        g = np.array([[5., 1., 1., 1., 1., 1., 1., 1., 1.]])
        np.testing.assert_array_equal(hybrid_ua(g, np.arange(9)), strongest(g, 1))
        points = np.array([[0, 0], [1, 1], [100, 101], [100, 100]])
        groups = geographical_groups(points, 2, 99)
        np.testing.assert_array_equal(groups, geographical_groups(points, 2, 99))
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])

    def test_fairdiff_strict_threshold_previous_and_current(self):
        now = np.array([[1., 2.], [2., 3.], [3., 4.], [100., 120.]])
        prev = now.copy()
        prev[2, 0] = 5.
        old = np.repeat([[True, False]], 4, axis=0)
        # ceil((1-Jain) * 4) = 3. UE2 is at the threshold, and declining.
        np.testing.assert_array_equal(fairdiff(now, ~old, prev, old)[:, 1], [1, 1, 1, 0])
        np.testing.assert_array_equal(fairdiff(now, ~old, now, old)[:, 1], [1, 1, 0, 0])
        equal = np.repeat([[1., 2.]], 4, axis=0)
        np.testing.assert_array_equal(fairdiff(equal, ~old, equal, old), old)

    def test_fairdiff_compares_total_linear_power_with_db_margin(self):
        g = np.array([[1., 2., .7], [1., 2., .8]])
        old = np.repeat([[True, True, False]], 2, axis=0)
        new = np.ones_like(old)
        np.testing.assert_array_equal(fairdiff(g, new, 2*g, old)[:, 2], [0, 1])

    def test_priority_locks_primary_and_replaces_secondary(self):
        # AP2 has one primary and one open slot. UE1 displaces UE0's secondary.
        g = np.array([[12., .1, 4.], [.1, 10., 5.], [.1, .1, 2.]])
        x = restricted(g, 2)
        np.testing.assert_array_equal(x[:, 2], [0, 1, 1])
        self.assertTrue(x.diagonal().all())
        limited = restricted(np.array([[9., 1.], [6., 4.]]), 1,
                             level=[1, 2], service=[3, 1])
        np.testing.assert_array_equal(limited, [[0, 1], [1, 0]])
        with self.assertRaises(ValueError):
            restricted(g[:, :1], 2)

    def test_all_selectors_on_random_matrices(self):
        rng = np.random.default_rng(4312)
        groups = np.arange(30) % 6
        for _ in range(25):
            g = rng.lognormal(0., 3., size=(30, 30))
            last = strongest(g, 2)
            for name in PLAN['methods']:
                x, _ = select(name, g, groups, 10, g, last)
                self.assertTrue(x.dtype == bool and x.shape == g.shape and x.any(axis=1).all())
                if name.startswith('restricted'):
                    self.assertLessEqual(x.sum(axis=0).max(), int(name[-1]))
                if name == 'hybrid-size':
                    np.testing.assert_array_equal(x.sum(axis=1), hybrid_ua(g, groups).sum(axis=1))
                if name == 'fairdiff-top2':
                    np.testing.assert_array_equal(x, last)

    def test_invalid_inputs(self):
        for g in (np.zeros((2, 3)), [[1., np.nan]], [[1., -1.]], [0, 1]):
            with self.assertRaises(ValueError):
                capa(g, 2)
        with self.assertRaises(ValueError):
            capa([[1, 2]], 2, 1.5)
        with self.assertRaises(ValueError):
            strongest([[1, 2]], 3)
