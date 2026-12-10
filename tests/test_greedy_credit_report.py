"""Synthetic tests for the reusable greedy-prefix paired report."""
import unittest

import numpy as np

from scripts import report_greedy_credit as report


def _cell(rate: float):
    return {
        "config": {"num_env_steps": 9600},
        "evaluation_protocol": {"environment_config": {"radio": "common", "reward_mode": "team_rate"}},
        "evaluation_seeds": [90500],
        "evaluation_phase": "validation",
        "horizon": 200,
        "objective_seconds": 100.0,
        "sum_rate_mbps": rate,
        "scenarios": [{"scenario_seed": 90500, "initial_state_digest": "d",
                       "sum_rate_mbps": rate}],
    }


def _panels(rate: float):
    return {(speed, 137): _cell(rate + speed) for speed in report.SPEEDS}


def _scene_rows(rate: float = 100.0):
    rows = []
    for speed in report.SPEEDS:
        for seed in (137, 251):
            for actor in report.ACTORS:
                for scene in report.SCENES:
                    rows.append({
                        "speed": str(speed), "train_seed": str(seed), "actor": actor,
                        "scenario": str(scene), "digest": "d" * 64,
                        "rate_mbps": str(rate + speed),
                    })
    return rows


class ZeroDiffTests(unittest.TestCase):
    def test_identical_panels_produce_zero_gain(self):
        summary = report.compute(_panels(10.0), _panels(10.0))[0]
        self.assertTrue(all(abs(value) < 1e-12 for value in summary["gain_mbps"]))
        self.assertTrue(all(abs(value) < 1e-12 for value in summary["adjacent_mbps"]))
        self.assertAlmostEqual(summary["slope"], 0.0)

    def test_identical_interaction_is_zero(self):
        interaction = np.zeros((4, 2, 8), dtype=float)
        summary = report.interaction_summary(interaction)
        self.assertAlmostEqual(summary["overall_mean_mbps"], 0.0)
        for speed in report.SPEEDS:
            self.assertAlmostEqual(summary["by_speed"][str(speed)]["mean_mbps"], 0.0)

    def test_interaction_sign(self):
        interaction = np.zeros((4, 2, 8), dtype=float)
        # candidate TF change = +2, candidate MLP change = -1 -> interaction +3
        interaction[:, :, :] = 3.0
        summary = report.interaction_summary(interaction)
        self.assertAlmostEqual(summary["overall_mean_mbps"], 3.0)
        self.assertAlmostEqual(summary["by_speed"]["30"]["mean_mbps"], 3.0)


class PairingRejectionTests(unittest.TestCase):
    def test_digest_mismatch_in_cell_is_rejected(self):
        template = _cell(10.0)
        rates = {90500: 10.0}
        with self.assertRaisesRegex(report.ReportError, "digest"):
            report.make_cell(template, rates, {90500: "x" * 64}, "test")

    def test_duplicate_scene_cell_is_rejected(self):
        rows = _scene_rows()
        rows.append(dict(rows[0]))
        with self.assertRaisesRegex(report.ReportError, "duplicate"):
            report.validate_scenes(rows, "synthetic")

    def test_zero_self_rows_pass_grid(self):
        result = report.validate_scenes(_scene_rows(), "synthetic")
        self.assertEqual(len(result), 128)

    def test_registration_budget_mismatch_is_rejected(self):
        candidate = {"new_steps": 1600, "seeds": [137, 251],
                     "eval_scenes": list(report.SCENES)}
        sampling = {"new_steps": 800, "seeds": [137, 251],
                    "eval_scenes": list(report.SCENES)}
        with self.assertRaisesRegex(report.ReportError, "new_steps"):
            report.validate_registration(candidate, sampling)

    def test_registration_seed_mismatch_is_rejected(self):
        candidate = {"new_steps": 1600, "seeds": [137, 251],
                     "eval_scenes": list(report.SCENES)}
        sampling = {"new_steps": 1600, "seeds": [137, 999],
                    "eval_scenes": list(report.SCENES)}
        with self.assertRaisesRegex(report.ReportError, "seeds"):
            report.validate_registration(candidate, sampling)


class SplitCreditModeTests(unittest.TestCase):
    def test_original_mode_still_requires_greedy_credit(self):
        self.assertEqual(report.validate_credit_mode({"greedy_credit": True}, False),
                         "greedy_credit")
        with self.assertRaisesRegex(report.ReportError, "greedy_credit=true"):
            report.validate_credit_mode({"greedy_credit": False}, False)

    def test_split_mode_requires_split_and_no_greedy(self):
        self.assertEqual(report.validate_credit_mode(
            {"greedy_credit": False, "split_credit": True}, True), "split_credit")
        with self.assertRaisesRegex(report.ReportError, "split_credit=true"):
            report.validate_credit_mode({"greedy_credit": False}, True)
        with self.assertRaisesRegex(report.ReportError, "greedy_credit=false"):
            report.validate_credit_mode({"greedy_credit": True, "split_credit": True}, True)

    def test_original_mode_rejects_ambiguous_split_registration(self):
        with self.assertRaisesRegex(report.ReportError, "non-split"):
            report.validate_credit_mode(
                {"greedy_credit": True, "split_credit": True}, False)

    def test_split_metadata_states_same_peers_and_only_change(self):
        metadata = report.experiment_metadata("split_credit")
        self.assertEqual(metadata["credit_mode"], "split_credit")
        self.assertTrue(metadata["same_random_sampled_peers"])
        self.assertIn("mode and within-mode size", metadata["only_changed"])
        self.assertEqual(report.experiment_metadata("greedy_credit")["credit_mode"],
                         "greedy_credit")


class PowerContextModeTests(unittest.TestCase):
    def test_power_context_requires_flags(self):
        registration = {"greedy_credit": False, "split_credit": False,
                        "power_context": True, "new_parameters": 270}
        self.assertEqual(report.validate_credit_mode(registration, False, True),
                         "power_context")
        with self.assertRaisesRegex(report.ReportError, "power_context=true"):
            report.validate_credit_mode({"greedy_credit": False, "split_credit": False},
                                        False, True)
        with self.assertRaisesRegex(report.ReportError, "split_credit=false"):
            report.validate_credit_mode({"greedy_credit": False, "split_credit": True,
                                         "power_context": True}, False, True)
        with self.assertRaisesRegex(report.ReportError, "greedy_credit=false"):
            report.validate_credit_mode({"greedy_credit": True, "split_credit": False,
                                         "power_context": True}, False, True)

    def test_power_context_and_split_are_mutually_exclusive(self):
        with self.assertRaisesRegex(report.ReportError, "mutually exclusive"):
            report.validate_credit_mode({}, True, True)

    def test_power_context_architecture_changes_only_adapter_parameters(self):
        sampling = {"train_backbone": True, "center_updates": True,
                    "centering_bank_size": 256, "new_parameters": 180}
        candidate = dict(sampling, new_parameters=270)
        report.validate_architecture(candidate, sampling, "power_context")
        with self.assertRaisesRegex(report.ReportError, "270"):
            report.validate_architecture(dict(sampling, new_parameters=180), sampling,
                                         "power_context")
        with self.assertRaisesRegex(report.ReportError, "180"):
            report.validate_architecture(candidate, dict(sampling, new_parameters=270),
                                         "power_context")
        with self.assertRaisesRegex(report.ReportError, "new_parameters"):
            report.validate_architecture(dict(sampling, new_parameters=181), sampling,
                                         "greedy_credit")

    def test_power_context_metadata_states_co_varying_features_and_equal_tf_mlp_delta(self):
        metadata = report.experiment_metadata("power_context")
        self.assertEqual(metadata["credit_mode"], "power_context")
        self.assertTrue(metadata["features_and_capacity_co_vary"])
        self.assertTrue(metadata["tf_mlp_increment_same"])
        self.assertEqual(metadata["adapter_parameters"],
                         {"sampling": 180, "candidate": 270, "delta": 90})
        self.assertIn("features and capacity change together", metadata["only_changed"])


if __name__ == "__main__":
    unittest.main()
