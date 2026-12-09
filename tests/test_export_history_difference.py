"""In-memory history-difference exporter tests built from the committed paper reference.

The fixture is derived from ``paper-validation-reference.json``; it does not
depend on untracked analysis_outputs, does not read a live experiment, and
creates no result files.
"""
import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import export_history_difference as exporter


def _base_evaluation(switch: int, actor: str, speed: int, seed: int, paper_by_key: dict):
    evaluation = copy.deepcopy(paper_by_key[(speed, seed)])
    evaluation["config"] = {
        **evaluation.get("config", {}),
        "ue_speed": float(speed), "seed": seed, "num_env_steps": exporter.STEPS,
        "paper_actor": actor, "paper_history_difference": switch,
    }
    rates = []
    for source in evaluation["scenarios"]:
        rate = float(source["sum_rate_mbps"])
        rates.append(rate)
        counts = {name: 0 for name in exporter.ACTION_NAMES}
        counts["NC"] = exporter.ACTION_TOTAL
        source.update({
            "training_seed": seed,
            "decision_steps": exporter.DECISION_STEPS,
            "sum_rate_mbps": rate,
            "joint_action_counts": counts,
            "csi_age_p95_ms": 1.0,
            "air_sum_rate_mbps": rate + 100.0,
            "data_fronthaul_mbps": rate,
            "fronthaul_queue_delay_ms": 0.5,
            "fronthaul_service_utilization": 0.5,
            "fronthaul_queue_ratio": 0.0,
            "fronthaul_drop_ratio": 0.0,
        })
    evaluation["scenarios"] = evaluation["scenarios"]
    evaluation["sum_rate_mbps"] = float(np.mean(rates))
    return evaluation


def _fixture():
    paper, paper_by_key = exporter.load_paper_reference()
    cells = {}
    for switch in exporter.SWITCHES:
        for speed in exporter.SPEEDS:
            for actor in exporter.ACTORS:
                for seed in exporter.SEEDS:
                    cells[switch, speed, actor, seed] = _base_evaluation(
                        switch, actor, speed, seed, paper_by_key)
    return {
        "registration": {"actors": list(exporter.ACTORS), "speeds": list(exporter.SPEEDS),
                         "seeds": list(exporter.SEEDS), "development": list(exporter.SCENES),
                         "steps": 9600},
        "hash": "fixture", "cells": cells, "paper": paper, "paper_by_key": paper_by_key,
    }


class ExporterTests(unittest.TestCase):
    def setUp(self):
        self.state = _fixture()

    def test_reads_both_switches_and_builds_pair_records(self):
        records = exporter.scene_records(self.state)
        self.assertEqual(len(records), 256)
        self.assertEqual({r["history_difference"] for r in records}, {0, 1})
        self.assertEqual({r["actor"] for r in records}, {"transformer", "track_mlp"})
        self.assertEqual({r["speed"] for r in records}, {0, 5, 15, 30})
        self.assertEqual({r["train_seed"] for r in records}, {137, 251})
        self.assertTrue(all(sum(r[f"share_{name}"] for name in exporter.ACTION_NAMES) == 1.0
                            for r in records))
        self.assertIn("fronthaul_queue_ratio", records[0])
        diagnostics = exporter.diagnostics(records)
        self.assertEqual(diagnostics["0"]["transformer"]["0"]["scenes"], 16)
        self.assertTrue("action_share_mean" in diagnostics["1"]["track_mlp"]["30"])

    def test_identical_switch_fixture_has_zero_switch_effect_and_interaction(self):
        summaries, interaction = exporter.summarize(self.state)
        self.assertEqual(set(summaries), {
            "ordinary_tf_vs_ordinary_mlp", "difference_tf_vs_difference_mlp",
            "tf_switch_effect", "mlp_switch_effect", "ordinary_tf_vs_paper",
            "difference_tf_vs_paper", "ordinary_mlp_vs_paper", "difference_mlp_vs_paper"})
        self.assertTrue(all(abs(value) < 1e-12 for value in summaries["tf_switch_effect"]["gain_mbps"]))
        self.assertTrue(all(abs(value) < 1e-12 for value in summaries["mlp_switch_effect"]["gain_mbps"]))
        self.assertTrue(all(abs(item["ci95"][0]) < 1e-12 and abs(item["ci95"][1]) < 1e-12
                            for item in interaction["summary"]["by_speed"].values()))

    def test_load_cell_rejects_switch_flag_mismatch(self):
        evaluation = self.state["cells"][1, 5, "transformer", 251]
        evaluation["config"]["paper_history_difference"] = 0  # path says dev_1
        with patch.object(exporter, "read_json", return_value=evaluation):
            with patch.object(Path, "is_file", return_value=True):
                with self.assertRaisesRegex(exporter.ExportError, "paper_history_difference"):
                    exporter.load_cell(Path("run"), "hash", 1, 5, "transformer", 251)

    def test_validate_cells_rejects_switch_flag_mismatch(self):
        self.state["cells"][1, 5, "transformer", 251]["config"]["paper_history_difference"] = 0
        with self.assertRaisesRegex(exporter.ExportError, "paper_history_difference"):
            exporter.validate_cells(self.state["cells"], self.state["paper_by_key"])

    def test_incomplete_cell_is_rejected(self):
        del self.state["cells"][1, 15, "track_mlp", 251]
        with self.assertRaisesRegex(exporter.ExportError, "32 history-difference"):
            exporter.validate_cells(self.state["cells"], self.state["paper_by_key"])

    def test_bad_digest_is_rejected(self):
        self.state["cells"][1, 0, "transformer", 137]["scenarios"][0]["initial_state_digest"] = "x" * 64
        with self.assertRaisesRegex(exporter.ExportError, "digest"):
            exporter.validate_cells(self.state["cells"], self.state["paper_by_key"])

    def test_nonvalidation_or_wrong_steps_is_rejected(self):
        evaluation = self.state["cells"][0, 5, "track_mlp", 137]
        evaluation["evaluation_phase"] = "test"
        with self.assertRaisesRegex(exporter.ExportError, "validation"):
            exporter.validate_cells(self.state["cells"], self.state["paper_by_key"])
        evaluation["evaluation_phase"] = "validation"
        evaluation["horizon"] = 199
        with self.assertRaisesRegex(exporter.ExportError, "200"):
            exporter.validate_cells(self.state["cells"], self.state["paper_by_key"])
        evaluation["horizon"] = 200
        evaluation["config"]["num_env_steps"] = 8000
        with self.assertRaisesRegex(exporter.ExportError, "9600"):
            exporter.validate_cells(self.state["cells"], self.state["paper_by_key"])

    def test_action_counts_negative_noninteger_wrong_total_and_steps(self):
        scene = self.state["cells"][0, 0, "transformer", 137]["scenarios"][0]
        scene["joint_action_counts"]["NC"] = -1
        with self.assertRaisesRegex(exporter.ExportError, "non-negative"):
            exporter.scene_records(self.state)
        scene = self.state["cells"][0, 0, "transformer", 137]["scenarios"][0]
        scene["joint_action_counts"]["NC"] = 1.5
        with self.assertRaisesRegex(exporter.ExportError, "integer"):
            exporter.scene_records(self.state)
        scene = self.state["cells"][0, 0, "transformer", 137]["scenarios"][0]
        scene["joint_action_counts"]["NC"] = 5999
        with self.assertRaisesRegex(exporter.ExportError, "action total"):
            exporter.scene_records(self.state)
        scene = self.state["cells"][0, 0, "transformer", 137]["scenarios"][0]
        scene["joint_action_counts"]["NC"] = exporter.ACTION_TOTAL
        scene["decision_steps"] = 199
        with self.assertRaisesRegex(exporter.ExportError, "decision_steps"):
            exporter.scene_records(self.state)

    def test_switch_values_change_the_switch_effect(self):
        for speed in exporter.SPEEDS:
            for seed in exporter.SEEDS:
                evaluation = self.state["cells"][1, speed, "transformer", seed]
                for scene in evaluation["scenarios"]:
                    scene["sum_rate_mbps"] += 10.0
                evaluation["sum_rate_mbps"] += 10.0
        summaries, interaction = exporter.summarize(self.state)
        self.assertTrue(all(abs(value - 10.0) < 1e-9 for value in
                            summaries["tf_switch_effect"]["gain_mbps"]))
        self.assertTrue(all(abs(value) < 1e-9 for value in
                            summaries["mlp_switch_effect"]["gain_mbps"]))
        for item in interaction["summary"]["by_speed"].values():
            self.assertAlmostEqual(item["mean_mbps"], 10.0)

    def test_overall_interaction_interval_uses_all_speeds(self):
        values = np.zeros((4, 2, 8), dtype=float)
        for index in range(4):
            values[index, :, :] = index * 5.0
        result = exporter.bootstrap_summary(values, draws=300)
        self.assertAlmostEqual(result["overall_mean_mbps"], 7.5)
        self.assertAlmostEqual(result["overall_ci95"][0], 7.5)
        self.assertAlmostEqual(result["overall_ci95"][1], 7.5)
        varied = np.random.default_rng(7).normal(size=(4, 2, 8))
        varied_result = exporter.bootstrap_summary(varied, draws=300)
        self.assertGreater(varied_result["overall_ci95"][1] - varied_result["overall_ci95"][0], 0.0)


if __name__ == "__main__":
    unittest.main()
