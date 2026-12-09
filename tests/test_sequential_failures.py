"""Tests for sequential-credit failure pairing and descriptive counts."""
import unittest

from scripts import report_sequential_failures as failures


def _digest(actor: str, speed: int, seed: int, scenario: int) -> str:
    return f"{speed}:{seed}:{scenario}".ljust(64, "0")


def _credit_rows():
    rows = []
    for actor in ("transformer", "track_mlp"):
        for speed in failures.SPEEDS:
            for seed in failures.SEEDS:
                for scenario in failures.SCENARIOS:
                    rows.append({
                        "speed": str(speed), "train_seed": str(seed), "actor": actor,
                        "scenario": str(scenario),
                        "digest": _digest(actor, speed, seed, scenario),
                        "rate_mbps": "100.0" if actor == "transformer" else "90.0",
                        "nonanchor_decisions": "10",
                    })
    return rows


def _initial_rows(seed=0):
    rows = []
    for actor in ("transformer", "track_mlp"):
        for speed in failures.SPEEDS:
            for train_seed in failures.SEEDS:
                for scenario in failures.SCENARIOS:
                    seed += 1
                    rows.append({
                        "speed": str(speed), "actor": actor, "train_seed": str(train_seed),
                        "scenario": str(scenario), "sequential": "1",
                        "digest": _digest(actor, speed, train_seed, scenario),
                        "rate_mbps": "95.0" if actor == "transformer" else "90.0",
                        "nonanchor_decisions": "1000",
                    })
    return rows


class PairingTests(unittest.TestCase):
    def test_valid_counts_and_direction(self):
        credit = failures.validate_credit(_credit_rows())
        initial = failures.validate_initial(_initial_rows())
        pairs = failures.pair_scenes(credit, initial)
        self.assertEqual(len(pairs), 64)
        self.assertTrue(all(row["delta_vs_initial_mbps"] == 5.0 for row in pairs))
        self.assertTrue(all(row["delta_vs_mlp_mbps"] == 10.0 for row in pairs))
        self.assertFalse(any(row["negative_vs_initial"] for row in pairs))
        self.assertFalse(any(row["negative_vs_mlp"] for row in pairs))

    def test_wrong_digest_pairing_is_rejected(self):
        credit = failures.validate_credit(_credit_rows())
        initial_rows = _initial_rows()
        initial_rows[0]["digest"] = "x" * 64
        initial = failures.validate_initial(initial_rows)
        with self.assertRaisesRegex(failures.FailureError, "digest mismatch"):
            failures.pair_scenes(credit, initial)

    def test_credit_transformer_and_mlp_digest_must_match(self):
        credit_rows = _credit_rows()
        credit_rows[0]["digest"] = "y" * 64
        credit = failures.validate_credit(credit_rows)
        initial = failures.validate_initial(_initial_rows())
        with self.assertRaisesRegex(failures.FailureError, "digest mismatch"):
            failures.pair_scenes(credit, initial)

    def test_missing_and_duplicate_cells_are_rejected(self):
        rows = _credit_rows()
        with self.assertRaisesRegex(failures.FailureError, "expected 128"):
            failures.validate_credit(rows[:-1])
        rows = _credit_rows()
        rows.append(dict(rows[0]))
        with self.assertRaisesRegex(failures.FailureError, "expected 128|duplicate"):
            failures.validate_credit(rows)
        initial_rows = _initial_rows()
        initial_rows.append(dict(initial_rows[0]))
        with self.assertRaisesRegex(failures.FailureError, "expected 128|duplicate"):
            failures.validate_initial(initial_rows)


class FailureCountTests(unittest.TestCase):
    def test_negative_cells_ranges_and_seed_means(self):
        credit = failures.validate_credit(_credit_rows())
        initial = failures.validate_initial(_initial_rows())
        pairs = failures.pair_scenes(credit, initial)
        # Make the first seed's first scene a negative against the initial policy.
        pairs[0]["delta_vs_initial_mbps"] = -1.0
        pairs[0]["negative_vs_initial"] = True
        stats = failures.per_speed_stats(pairs, 0, "delta_vs_initial_mbps")
        self.assertEqual(stats["negative_count"], 1)
        self.assertEqual(stats["negative_cells"], ["137:90500"])
        self.assertAlmostEqual(stats["min"], -1.0)
        self.assertAlmostEqual(stats["seed_means"][137], (7 * 5.0 - 1.0) / 8.0)
        self.assertAlmostEqual(stats["seed_means"][251], 5.0)


if __name__ == "__main__":
    unittest.main()
