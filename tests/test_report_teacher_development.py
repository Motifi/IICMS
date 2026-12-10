"""Synthetic tests for the teacher-initialized PPO development report."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts import report_teacher_development as report

SPEEDS = [0, 5, 15, 30]
SEEDS = [137, 251]
SCENARIOS = list(range(90500, 90508))
ACTORS = ("transformer", "track_mlp")


def base_rate(actor, speed, seed, scenario):
    offset = 30.0 if actor == "transformer" else 20.0
    return 900.0 + 20.0 * speed + (seed % 10) + 0.1 * (scenario - SCENARIOS[0]) + offset


def teacher_rate(actor, speed, seed, scenario):
    bonus = 25.0 + speed if actor == "transformer" else 10.0 + speed
    return base_rate(actor, speed, seed, scenario) + bonus


def prefit_rate(actor, speed, seed, scenario):
    return teacher_rate(actor, speed, seed, scenario) - (5.0 + speed + 0.01 * (scenario - SCENARIOS[0]))


def evaluation(actor, speed, seed, rate_function, init_path=None):
    scenes = [{"scenario_seed": scenario,
               "initial_state_digest": f"digest-{speed}-{scenario}",
               "sum_rate_mbps": rate_function(actor, speed, seed, scenario)}
              for scenario in SCENARIOS]
    config = {
        "paper_actor": actor, "ue_speed": float(speed), "seed": seed,
        "num_env_steps": 9600, "paper_share_actor": 1, "reward_mode": "team_rate", "gamma": 0.0,
    }
    if init_path is not None:
        config["paper_actor_init"] = str(init_path)
        config["paper_actor_init_sha256"] = "a" * 64
    return {
        "config": config,
        "evaluation_phase": "validation",
        "evaluation_seeds": SCENARIOS,
        "objective_seconds": 100,
        "horizon": 200,
        "scenarios": scenes,
        "sum_rate_mbps": sum(scene["sum_rate_mbps"] for scene in scenes) / len(scenes),
        "evaluation_protocol": {
            "test_protocol_id": "synthetic",
            "environment_config": {"radio_model": "paper", "reward_mode": "team_rate"},
        },
    }


def prefit(actor, speed, seed):
    scenes = [{"scenario": scenario,
               "sum_rate_mbps": prefit_rate(actor, speed, seed, scenario)} for scenario in SCENARIOS]
    return {
        "actor": actor, "speed": float(speed), "training_seed": seed,
        "mean_mbps": sum(scene["sum_rate_mbps"] for scene in scenes) / len(scenes),
        "diagnostic_mean_estimated_regret_mbps": 0.1,
        "best_constant_estimated_regret_mbps": 1.5,
        "diagnostic_teacher_tie_accuracy": 0.75,
        "scenarios": scenes,
    }


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf8")


def build_panels(base):
    teacher = base / "teacher"
    ordinary = base / "ordinary"
    registration = {
        "training_seeds": SEEDS, "scenarios": SCENARIOS, "ppo_steps": 9600,
        "prefit": {"epochs": 40, "batch": 256, "lr": 0.001,
                   "score_temperature_mbps": 5, "device": "cuda"},
        "teacher_training_scenarios": list(range(410000, 410016)),
        "teacher_diagnostic_scenarios": list(range(410016, 410020)),
        "extra_simulation_cost": ("per speed: 3200 behavior slots; 160 labeled slots, each 271 scored "
                                  "profiles x 8 synthetic channels; Shared data across actors and training seeds"),
        "sources": {"scripts/run_teacher_initialized_ppo.py": "cafe"},
    }
    write_json(teacher / "registration.json", registration)
    for actor in ACTORS:
        for speed in SPEEDS:
            for seed in SEEDS:
                init = base / "prefit" / f"{actor}_{speed}_{seed}.pt"
                write_json(teacher / f"v{speed}" / f"{actor}_s{seed}" / "evaluation.json",
                           evaluation(actor, speed, seed, teacher_rate, init))
                write_json(teacher / "prefit" / f"v{speed}" / f"{actor}_s{seed}" / "prefit.json",
                           prefit(actor, speed, seed))
                write_json(ordinary / f"v{speed}" / f"{actor}_s{seed}" / "evaluation.json",
                           evaluation(actor, speed, seed, base_rate))
    return teacher, ordinary, registration


def read_csv(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


class ReportTeacherDevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.teacher, self.ordinary, self.registration = build_panels(self.base)
        self.out = self.base / "report"

    def run_cli(self):
        return report.main([str(self.teacher), str(self.ordinary), "--out", str(self.out)])

    def test_happy_path_outputs_and_content(self):
        self.assertEqual(self.run_cli(), 0)
        expected = ["result.md", "comparisons.json", "teacher_vs_ordinary.csv",
                    "teacher_transformer_vs_track_mlp.csv", "paired_scenes.csv",
                    "prefit_finetune.csv", "prefit_finetune.json", "training_cost.json"]
        for name in expected:
            self.assertTrue((self.out / name).is_file(), name)
        self.assertEqual(len(read_csv(self.out / "teacher_vs_ordinary.csv")), 8)
        self.assertEqual(len(read_csv(self.out / "teacher_transformer_vs_track_mlp.csv")), 4)
        self.assertEqual(len(read_csv(self.out / "paired_scenes.csv")), 3 * 4 * 2 * 8)
        self.assertEqual(len(read_csv(self.out / "prefit_finetune.csv")), 2 * 4 * 2 * 8)
        comparisons = json.loads((self.out / "comparisons.json").read_text(encoding="utf8"))
        for name in ("teacher_vs_ordinary:transformer", "teacher_vs_ordinary:track_mlp",
                     "teacher_transformer_vs_track_mlp"):
            summary = comparisons["comparisons"][name]
            self.assertEqual(len(summary["slope_ci95"]), 2)
            self.assertEqual(len(summary["adjacent_mbps"]), 3)
            self.assertEqual(len(summary["gain_percent_ci95"]), 4)
        prefit_payload = json.loads((self.out / "prefit_finetune.json").read_text(encoding="utf8"))
        delta = prefit_payload["transformer:0"]["finetune_delta_mean_mbps"]
        expected_delta = sum(teacher_rate("transformer", 0, 137, scenario)
                             - prefit_rate("transformer", 0, 137, scenario)
                             for scenario in SCENARIOS) / len(SCENARIOS)
        self.assertAlmostEqual(delta, expected_delta, places=6)
        cost = json.loads((self.out / "training_cost.json").read_text(encoding="utf8"))
        self.assertEqual(cost["behavior_simulation_steps_per_speed"], 3200)
        self.assertEqual(cost["label_timepoints_per_speed"], 160)
        self.assertEqual(cost["profiles_per_label_timepoint"], 271)
        self.assertEqual(cost["self_sampled_channels_per_profile"], 8)
        self.assertTrue(cost["shared_across_actors_and_training_seeds"])
        self.assertIn("不能", cost["note"])
        text = (self.out / "result.md").read_text(encoding="utf8")
        self.assertIn("prefit", text)
        self.assertIn("从该权重继续训练", text)
        self.assertIn("不能宣称两者总计算预算相等", text)
        self.assertIn("相邻差", text)
        for path in self.out.iterdir():
            if path.suffix in (".md", ".json", ".csv"):
                content = path.read_text(encoding="utf8")
                self.assertNotIn(str(self.teacher), content)
                self.assertNotIn(str(self.ordinary), content)
                self.assertIsNone(report.ABS_PATH.search(content))

    def test_missing_prefit_fails_without_output(self):
        (self.teacher / "prefit" / "v0" / "transformer_s137" / "prefit.json").unlink()
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_missing_scenario_fails(self):
        path = self.teacher / "v5" / "track_mlp_s251" / "evaluation.json"
        data = json.loads(path.read_text(encoding="utf8"))
        data["scenarios"] = data["scenarios"][:-1]
        write_json(path, data)
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_digest_mismatch_fails(self):
        path = self.ordinary / "v15" / "transformer_s251" / "evaluation.json"
        data = json.loads(path.read_text(encoding="utf8"))
        data["scenarios"][3]["initial_state_digest"] = "different"
        write_json(path, data)
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_config_mismatch_fails(self):
        path = self.teacher / "v30" / "transformer_s137" / "evaluation.json"
        data = json.loads(path.read_text(encoding="utf8"))
        data["config"]["gamma"] = 0.99
        write_json(path, data)
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_missing_ordinary_cell_fails(self):
        (self.ordinary / "v0" / "track_mlp_s137" / "evaluation.json").unlink()
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_registration_scenarios_mismatch_fails(self):
        path = self.teacher / "registration.json"
        data = json.loads(path.read_text(encoding="utf8"))
        data["teacher_training_scenarios"] = data["teacher_training_scenarios"][:15]
        write_json(path, data)
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_cost_record_mismatch_fails(self):
        path = self.teacher / "registration.json"
        data = json.loads(path.read_text(encoding="utf8"))
        data["extra_simulation_cost"] = "per speed: 3200 behavior slots"
        write_json(path, data)
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_prefit_scenario_mismatch_fails(self):
        path = self.teacher / "prefit" / "v15" / "track_mlp_s137" / "prefit.json"
        data = json.loads(path.read_text(encoding="utf8"))
        data["scenarios"][0]["scenario"] = 90501
        write_json(path, data)
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_missing_teacher_initialization_fails(self):
        path = self.teacher / "v0" / "transformer_s137" / "evaluation.json"
        data = json.loads(path.read_text(encoding="utf8"))
        del data["config"]["paper_actor_init"]
        write_json(path, data)
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_unexpected_actor_fails(self):
        source = self.ordinary / "v0" / "transformer_s137" / "evaluation.json"
        data = json.loads(source.read_text(encoding="utf8"))
        data["config"]["paper_actor"] = "shared_attention"
        write_json(self.ordinary / "v0" / "shared_attention_s137" / "evaluation.json", data)
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
