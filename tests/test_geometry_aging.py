"""Small unit tests for the geometry x aging diagnostic definitions."""
import unittest

import numpy as np

from scripts import audit_paper_geometry_aging as diagnostic


class TwoByTwoTests(unittest.TestCase):
    def test_decomposition_and_closed_reconstruction(self):
        y11, y01, y10, y00 = 12.0, 8.0, 10.0, 9.0
        d = diagnostic.decompose(y11, y01, y10, y00)
        self.assertAlmostEqual(d["geometry"], (12 + 10 - 8 - 9) / 2)
        self.assertAlmostEqual(d["aging"], (12 + 8 - 10 - 9) / 2)
        self.assertAlmostEqual(d["interaction"], 12 - 10 - 8 + 9)
        rebuilt = diagnostic.reconstruct(d)
        self.assertAlmostEqual(rebuilt[1, 1], y11)
        self.assertAlmostEqual(rebuilt[0, 1], y01)
        self.assertAlmostEqual(rebuilt[1, 0], y10)
        self.assertAlmostEqual(rebuilt[0, 0], y00)
        self.assertAlmostEqual(diagnostic.closure_error(y11, y01, y10, y00), 0.0)

    def test_zero_effects_when_all_cells_equal(self):
        d = diagnostic.decompose(7.0, 7.0, 7.0, 7.0)
        self.assertAlmostEqual(d["geometry"], 0.0)
        self.assertAlmostEqual(d["aging"], 0.0)
        self.assertAlmostEqual(d["interaction"], 0.0)
        self.assertAlmostEqual(d["mean"], 7.0)

    def test_bootstrap_preserves_constant_mean(self):
        matrix = np.full((2, 8), 3.5)
        mean, ci = diagnostic.bootstrap_mean_ci(matrix, draws=200)
        self.assertAlmostEqual(mean, 3.5)
        self.assertAlmostEqual(ci[0], 3.5)
        self.assertAlmostEqual(ci[1], 3.5)


class FakeRadio:
    def __init__(self):
        self.rho = np.array([0.8, 0.9])
        self.age_s = np.array([0.001, 0.001])
        self.codebook = np.array([1.0, 2.0])
        self.rng_state = np.array([9, 9])


class FakeCore:
    def __init__(self):
        self.advanced = 0

        def advance():
            self.advanced += 1

        self._advance_positions = advance


class InterventionTests(unittest.TestCase):
    def test_geometry_zero_freezes_positions_and_aging_zero_idealises_reports(self):
        core, radio = FakeCore(), FakeRadio()
        diagnostic.apply_interventions(core, radio, 0, 0)
        core._advance_positions()
        self.assertEqual(core.advanced, 0)
        self.assertTrue(np.array_equal(radio.rho, np.ones(2)))
        self.assertTrue(np.array_equal(radio.age_s, np.zeros(2)))
        self.assertTrue(np.array_equal(radio.codebook, np.array([1.0, 2.0])))
        self.assertTrue(np.array_equal(radio.rng_state, np.array([9, 9])))

    def test_normal_geometry_and_aging_are_untouched(self):
        core, radio = FakeCore(), FakeRadio()
        before_rho = radio.rho.copy()
        before_age = radio.age_s.copy()
        diagnostic.apply_interventions(core, radio, 1, 1)
        core._advance_positions()
        self.assertEqual(core.advanced, 1)
        self.assertTrue(np.array_equal(radio.rho, before_rho))
        self.assertTrue(np.array_equal(radio.age_s, before_age))


if __name__ == "__main__":
    unittest.main()
