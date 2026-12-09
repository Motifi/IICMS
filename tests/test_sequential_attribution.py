"""Unit tests for independent sequential-attribution verification."""
import unittest

import numpy as np

from scripts import report_sequential_attribution as report


class DirectionTests(unittest.TestCase):
    def _arrays(self, gain: float):
        reference = np.full((4, 2, 8), 100.0)
        delta = np.full((4, 2, 8), gain)
        return delta, reference

    def test_positive_and_negative_gain_direction(self):
        delta, reference = self._arrays(2.5)
        summary = report.bootstrap_summary(delta, reference, (137, 251), tuple(range(90500, 90508)),
                                           draws=500)
        self.assertTrue(all(abs(value - 2.5) < 1e-12 for value in summary["gain_mbps"]))
        self.assertTrue(all(value > 0 for value in summary["gain_mbps"]))
        self.assertTrue(all(value > 0 for value in summary["mean_gain"] * np.ones(1)))

        delta, reference = self._arrays(-2.5)
        summary = report.bootstrap_summary(delta, reference, (137, 251), tuple(range(90500, 90508)),
                                           draws=500)
        self.assertTrue(all(abs(value + 2.5) < 1e-12 for value in summary["gain_mbps"]))
        self.assertTrue(all(value < 0 for value in summary["gain_mbps"]))

    def test_adjacent_directions(self):
        self.assertEqual(report.adjacent_directions([2.0, -1.0, 0.0]), ["up", "down", "flat"])


def _rows(seeds=(137, 251), scenes=tuple(range(90500, 90508))):
    rows = []
    for actor in ("transformer", "track_mlp"):
        for sequential in (0, 1):
            for speed in (0, 5, 15, 30):
                for seed in seeds:
                    for scene in scenes:
                        rows.append({
                            "speed": str(speed), "actor": actor, "train_seed": str(seed),
                            "scenario": str(scene), "sequential": str(sequential),
                            "digest": "a" * 64, "rate_mbps": "100.0",
                            "nonanchor_decisions": "1",
                        })
    return rows


class UniquenessTests(unittest.TestCase):
    def test_valid_grid_and_duplicate_or_missing_cell(self):
        rows = _rows()
        result = report.validate_unique_grid(rows, (137, 251), tuple(range(90500, 90508)),
                                             "development")
        self.assertEqual(len(result), 256)
        duplicate = _rows()
        duplicate[1] = dict(duplicate[0])
        with self.assertRaisesRegex(report.AttributionError, "duplicate"):
            report.validate_unique_grid(duplicate, (137, 251), tuple(range(90500, 90508)),
                                         "development")
        with self.assertRaisesRegex(report.AttributionError, "expected 256"):
            report.validate_unique_grid(rows[:-1], (137, 251), tuple(range(90500, 90508)),
                                         "development")

    def test_wrong_pool_value_and_bad_rate_are_rejected(self):
        rows = _rows()
        rows[0]["train_seed"] = "353"
        with self.assertRaises(report.AttributionError):
            report.validate_unique_grid(rows, (137, 251), tuple(range(90500, 90508)),
                                        "development")
        rows = _rows()
        rows[0]["rate_mbps"] = "-1"
        with self.assertRaisesRegex(report.AttributionError, "non-negative"):
            report.validate_unique_grid(rows, (137, 251), tuple(range(90500, 90508)),
                                        "development")

    def test_no_actor_is_unique_per_speed_scene(self):
        rows = [{
            "speed": str(speed), "actor": "none", "train_seed": "", "scenario": str(scene),
            "sequential": "1", "digest": "a" * 64, "rate_mbps": "100.0",
            "nonanchor_decisions": "1",
        } for speed in (0, 5, 15, 30) for scene in range(90500, 90508)]
        result = report.validate_no_actor(rows, (137, 251), tuple(range(90500, 90508)))
        self.assertEqual(len(result), 32)
        duplicate = rows + [dict(rows[0])]
        with self.assertRaisesRegex(report.AttributionError, "duplicate|expected 32"):
            report.validate_no_actor(duplicate, (137, 251), tuple(range(90500, 90508)))


if __name__ == "__main__":
    unittest.main()
