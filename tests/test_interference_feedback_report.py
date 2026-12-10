"""Synthetic validation and direction tests for the feedback report."""
import math
import unittest

from scripts import report_paper_interference_feedback as feedback


def _digest(actor: str, feedback_value: int, speed: int, seed: int, scenario: int) -> str:
    return f"{actor}:{feedback_value}:{speed}:{seed}:{scenario}".ljust(64, "0")


def _expected():
    result = {}
    for actor in feedback.ACTORS:
        result[actor] = {}
        for speed in feedback.SPEEDS:
            result[actor][speed] = {}
            for seed in feedback.TRAIN_SEEDS:
                result[actor][speed][seed] = {
                    scenario: _digest(actor, 0, speed, seed, scenario)
                    for scenario in feedback.SCENARIOS}
    return result


def _rows():
    rows = []
    for actor in feedback.ACTORS:
        for feedback_value in feedback.FEEDBACKS:
            for speed in feedback.SPEEDS:
                for seed in feedback.TRAIN_SEEDS:
                    for scenario in feedback.SCENARIOS:
                        rows.append({
                            "speed": str(speed), "train_seed": str(seed),
                            "scenario": str(scenario), "actor": actor,
                            "feedback": str(feedback_value),
                            "rate_mbps": f"{100.0 + speed + scenario % 7:.6f}",
                            "digest": _digest(actor, 0, speed, seed, scenario),
                        })
    return rows


def _cell(rate: float, scenario: int = 90500):
    return {
        "config": {"num_env_steps": 9600},
        "evaluation_protocol": {"environment_config": {"radio": "common", "reward_mode": "team_rate"}},
        "evaluation_seeds": [scenario],
        "evaluation_phase": "validation",
        "horizon": 200,
        "objective_seconds": 100.0,
        "sum_rate_mbps": rate,
        "scenarios": [{"scenario_seed": scenario, "initial_state_digest": "d",
                       "sum_rate_mbps": rate}],
    }


class ValidationTests(unittest.TestCase):
    def test_valid_synthetic_grid_passes(self):
        validated = feedback.validate_rows(_rows(), _expected())
        self.assertEqual(len(validated), 256)
        self.assertIn(("transformer", 1, 0, 137, 90500), validated)

    def test_bad_rate_and_digest_are_rejected(self):
        for mutate, marker in (
            (lambda rows: rows[0].update(rate_mbps="nan"), "finite"),
            (lambda rows: rows[0].update(rate_mbps="-1"), "non-negative"),
            (lambda rows: rows[0].update(digest="x" * 64), "digest"),
        ):
            rows = _rows()
            mutate(rows)
            with self.assertRaisesRegex(feedback.FeedbackError, marker):
                feedback.validate_rows(rows, _expected())

    def test_missing_duplicate_and_wrong_actor_feedback_fields(self):
        rows = _rows()
        with self.assertRaisesRegex(feedback.FeedbackError, "expected 256"):
            feedback.validate_rows(rows[:-1], _expected())
        rows = _rows()
        rows[1] = dict(rows[0])
        with self.assertRaisesRegex(feedback.FeedbackError, "duplicate"):
            feedback.validate_rows(rows, _expected())
        for field, value in (("actor", "resnet"), ("feedback", "2"), ("speed", "10"), ("scenario", "1")):
            rows = _rows()
            rows[0][field] = value
            with self.assertRaises(feedback.FeedbackError):
                feedback.validate_rows(rows, _expected())

    def test_wrong_fields_are_rejected(self):
        rows = _rows()
        rows[0]["extra"] = "x"
        with self.assertRaisesRegex(feedback.FeedbackError, "fields"):
            feedback.validate_rows(rows, _expected())
        rows = _rows()
        del rows[0]["rate_mbps"]
        with self.assertRaisesRegex(feedback.FeedbackError, "fields"):
            feedback.validate_rows(rows, _expected())


class DirectionTests(unittest.TestCase):
    def test_subtraction_direction(self):
        treatment = {}
        reference = {}
        for speed in feedback.SPEEDS:
            treatment[speed, 137] = _cell(100.0 + speed + 2.0)
            reference[speed, 137] = _cell(100.0 + speed)
        summary, rows = feedback.compute(treatment, reference)
        self.assertTrue(all(abs(gain - 2.0) < 1e-9 for gain in summary["gain_mbps"]))
        self.assertTrue(all(row["gain"] > 0 for row in rows))

        reversed_summary, reversed_rows = feedback.compute(reference, treatment)
        self.assertTrue(all(abs(gain + 2.0) < 1e-9 for gain in reversed_summary["gain_mbps"]))
        self.assertTrue(all(row["gain"] < 0 for row in reversed_rows))

    def test_build_input_cells_replaces_only_rates(self):
        actor = "transformer"
        template = _cell(1.0)
        matched = {actor: {(speed, 137): template for speed in feedback.SPEEDS}}
        rows = {}
        for speed in feedback.SPEEDS:
            for scenario in feedback.SCENARIOS:
                rows[(actor, 1, speed, 137, scenario)] = {
                    "actor": actor, "feedback": 1, "speed": speed, "train_seed": 137,
                    "scenario": scenario, "rate_mbps": 50.0 + speed,
                    "digest": "d",
                }
        cells = feedback.build_input_cells(rows, actor, 1, matched)
        self.assertAlmostEqual(cells[0, 137]["scenarios"][0]["sum_rate_mbps"], 50.0)
        self.assertEqual(cells[0, 137]["scenarios"][0]["initial_state_digest"], "d")
        self.assertEqual(cells[0, 137]["evaluation_protocol"], template["evaluation_protocol"])


if __name__ == "__main__":
    unittest.main()
