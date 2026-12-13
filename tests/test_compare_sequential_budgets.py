"""Synthetic-fixture tests for the paired sequential-decoder budget study.

These tests never train, never evaluate a real environment and never touch the registered
output directories: every run cell is a temporary-directory fake and the frozen decoder is
replaced where the pipeline is exercised.
"""
import copy
import csv
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import compare_sequential_budgets as study

COMMON = {
    "env_name": "IICMSMobility", "scenario_name": "PaperMobile", "algorithm_name": "mappo",
    "radio_model": "paper", "reward_mode": "paper", "num_aps": 30, "num_agents": 30,
    "antennas_per_ap": 4, "backhaul_lo": 50e6, "backhaul_hi": 200e6,
    "rate_req_lo_mbps": 2, "rate_req_hi_mbps": 20, "ap_min_distance": 0, "slot_dt": 0.5,
    "objective_horizon": 200, "qos_penalty_weight": 0, "obs_frames": 4, "obs_neighbor_ues": 0,
    "lr": 0.0003, "critic_lr": 0.0003, "ppo_epoch": 5, "n_training_threads": 1,
    "log_interval": 1, "vec_env": "dummy", "device": "cpu", "paper_radio_device": "numpy",
}
MATCHED = {"paper_share_actor": 1, "gamma": 0.0, "reward_mode": "team_rate",
           "paper_peer_baseline": 0, "paper_update_backend": "batched", "lr": 0.0003}
ACTION_NAMES = ("JT_L2", "JT_L3", "JT_L4", "JT_L5", "CB_L2", "CB_L3", "CB_L4", "CB_L5", "NC")


def frozen_fixture():
    return {
        "policy": ("initial sequential decoder; causal ridge scores and fixed per-speed anchor; "
                   "greedy conditional choices"),
        "order_rng": 71104,
        "logit_scale": 5,
        "anchors": {"0": "CB_L5", "5": "CB_L5", "15": "CB_L5", "30": "NC"},
        "teacher_training_scenes": list(range(410000, 410016)),
        "teacher_sha256": "a" * 64,
        "ridge_archive_sha256": "b" * 64,
        "shared_teacher_cost": "synthetic teacher fixture",
        "calibration": "synthetic calibration fixture",
        "comparison": "synthetic comparison fixture",
        "steps": 9600,
        "seeds": [593, 661],
        "scenarios": [107500, 107501],
        "speeds": [0, 5, 15, 30],
        "common": dict(COMMON),
        "settings": {"original": {"lr": 0.0001, "paper_share_actor": 0},
                     "track_mlp": dict(MATCHED), "transformer": dict(MATCHED)},
        "sources": {"scripts/confirm_sequential_decoder.py": "c" * 64,
                    "evaluate_iicms.py": "d" * 64},
    }


def identity_registration():
    return {"common": dict(COMMON),
            "settings": {actor: dict(MATCHED) for actor in study.ACTORS}}


def scenario_digest(speed, scene):
    return sha256(f"state|{speed}|{scene}".encode()).hexdigest()


def environment_config(config):
    keys = ("env_name", "scenario_name", "num_aps", "num_agents", "antennas_per_ap",
            "radio_model", "reward_mode", "slot_dt", "objective_horizon", "backhaul_lo",
            "backhaul_hi", "rate_req_lo_mbps", "rate_req_hi_mbps", "ap_min_distance",
            "qos_penalty_weight", "obs_frames", "obs_neighbor_ues")
    return {key: config[key] for key in keys}


def make_evaluation(config, run_dir):
    seeds = list(study.SCENES)
    digests = [scenario_digest(config["ue_speed"], scene) for scene in seeds]
    protocol = {
        "phase": study.PHASE, "seed_start": seeds[0], "episodes": len(seeds),
        "seed_range": [seeds[0], seeds[-1]], "seeds": seeds, "horizon": study.HORIZON,
        "execution_mode": "deterministic", "scenario_seed_policy": "evaluation_episode_seed",
        "initial_state_digests": digests, "environment_config": environment_config(config),
        "test_protocol_id": sha256(json.dumps([config["ue_speed"], seeds, study.PHASE, digests]).encode()).hexdigest(),
    }
    scenarios = [{"scenario_seed": scene, "initial_state_digest": digest,
                  "training_seed": config["seed"], "decision_steps": study.DECISION_STEPS,
                  "sum_rate_mbps": 1000.0 + 10.0 * config["ue_speed"] + 0.001 * config["seed"] + 0.01 * scene}
                 for scene, digest in zip(seeds, digests)]
    return {"run_dir": str(run_dir), "config": copy.deepcopy(config), "horizon": study.HORIZON,
            "objective_seconds": study.OBJECTIVE_SECONDS, "evaluation_phase": study.PHASE,
            "independent_test": False, "evaluation_seeds": seeds, "evaluation_protocol": protocol,
            "scenarios": scenarios,
            "sum_rate_mbps": float(np.mean([row["sum_rate_mbps"] for row in scenarios]))}


def decoded_fixture(evaluation):
    config = evaluation["config"]
    gain = (25.0 + config["ue_speed"]) if config["num_env_steps"] == study.BUDGETS["resume"] else 0.0
    scenarios = [{"scenario_seed": row["scenario_seed"],
                  "initial_state_digest": row["initial_state_digest"],
                  "decision_steps": study.DECISION_STEPS,
                  "sum_rate_mbps": row["sum_rate_mbps"] + gain
                  + (5.0 if config["paper_actor"] == "transformer" else 0.0),
                  "nonanchor_decisions": 0,
                  "joint_action_counts": {name: 0 for name in ACTION_NAMES},
                  "air_sum_rate_mbps": row["sum_rate_mbps"] + 10.0,
                  "data_fronthaul_mbps": row["sum_rate_mbps"],
                  "csi_age_p95_ms": 0.0, "fronthaul_service_utilization": 0.0}
                 for row in evaluation["scenarios"]]
    return {key: copy.deepcopy(evaluation[key]) for key in
            ("config", "horizon", "objective_seconds", "evaluation_phase", "evaluation_seeds",
             "evaluation_protocol", "run_dir")} | {
        "scenarios": scenarios,
        "sum_rate_mbps": float(np.mean([row["sum_rate_mbps"] for row in scenarios]))}


def cell_config(execution, actor, speed, seed, steps, experiment_prefix):
    name = f"{experiment_prefix}_v{speed}_{actor}_s{seed}"
    config = dict(execution)
    config.update(experiment_name=name, paper_actor=actor, seed=seed, ue_speed=speed,
                  num_env_steps=steps, save_training_state=True, episode_length=200,
                  n_rollout_threads=2, num_mini_batch=4)
    config.setdefault("resume_training_state", None)
    return config


def write_curve(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["environment_steps,sum_rate_mbps"]
    lines += [f"{step},{value}" for step, value in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf8")


class FakeRunCell:
    """Temporary-directory stand-in for run_paper_mobile.run_cell."""

    def __init__(self, root):
        self.root = Path(root)
        self.calls = []

    def __call__(self, folder, stage, speed, actor, seed, steps, execution, *,
                 panel=None, experiment_prefix=None):
        if stage != study.STAGE or panel != (study.SCENES[0], len(study.SCENES), study.PHASE):
            raise AssertionError("unexpected run_cell stage or panel")
        cell = Path(folder) / f"v{speed}" / f"{actor}_s{seed}"
        evaluation_path = cell / "evaluation.json"
        if evaluation_path.is_file():
            return json.loads(evaluation_path.read_text(encoding="utf8"))
        name = f"{experiment_prefix}_v{speed}_{actor}_s{seed}"
        self.calls.append((name, steps, dict(execution)))
        config = cell_config(execution, actor, speed, seed, steps, experiment_prefix)
        run_dir = self.root / name / "run1"
        (run_dir / "models").mkdir(parents=True)
        (run_dir / "logs").mkdir(parents=True)
        (run_dir / "models/training_state.pt").write_bytes(f"state:{name}:{steps}".encode())
        (run_dir / "config.json").write_text(json.dumps(config), encoding="utf8")
        (run_dir / "train_completed.json").write_text(json.dumps({"environment_steps": steps}), encoding="utf8")
        resume = execution.get("resume_training_state")
        start = 400
        rows = []
        if resume:
            source = Path(str(resume)).parent.parent
            source_lines = (source / "logs/curve.csv").read_text(encoding="utf8").splitlines()
            rows = [(int(line.split(",")[0]), line.split(",")[1]) for line in source_lines[1:]]
            start = 10000
        rows += [(step, str(1000.0 + 0.001 * steps + 0.01 * step))
                 for step in range(start, steps + 1, 400)]
        write_curve(run_dir / "logs/curve.csv", rows)
        evaluation = make_evaluation(config, run_dir)
        evaluation_path.parent.mkdir(parents=True, exist_ok=True)
        evaluation_path.write_text(json.dumps(evaluation), encoding="utf8")
        return evaluation


class FakeDecode:
    def __init__(self):
        self.calls = 0

    def __call__(self, evaluation):
        self.calls += 1
        return decoded_fixture(evaluation)


class CompareSequentialBudgetsTest(unittest.TestCase):
    def patched(self, temp, frozen=None):
        stack = ExitStack()
        stack.enter_context(patch.object(study, "STUDY", Path(temp) / "study"))
        stack.enter_context(patch.object(study, "REPORT", Path(temp) / "report"))
        stack.enter_context(patch.object(study, "protocol", lambda: copy.deepcopy(frozen or frozen_fixture())))
        return stack

    def test_registration_records_frozen_budget_method_and_code(self):
        with TemporaryDirectory() as temp, self.patched(temp):
            registration = study.registration()
            again = study.registration()
            self.assertEqual(registration, again)
        self.assertEqual(registration["budget"]["from_scratch"], 9600)
        self.assertEqual(registration["budget"]["resume"], 19200)
        self.assertEqual(set(registration["settings"]), set(study.ACTORS))
        self.assertEqual(registration["common"], COMMON)
        self.assertEqual(registration["settings"]["track_mlp"], MATCHED)
        self.assertEqual(registration["method"]["policy"], frozen_fixture()["policy"])
        self.assertEqual(registration["method"]["decoder_steps"], 9600)
        self.assertEqual(registration["method"]["teacher_sha256"], "a" * 64)
        self.assertEqual(registration["method"]["ridge_archive_sha256"], "b" * 64)
        self.assertEqual(registration["frozen_sha256"], study.canonical(frozen_fixture()))
        self.assertEqual(registration["code_sha256"], study.canonical(registration["code"]))
        self.assertIn("scripts/compare_sequential_budgets.py", registration["code"])
        self.assertIn("scripts/extend_paper_credit_budget.py", registration["code"])
        self.assertEqual(registration["code"]["scripts/confirm_sequential_decoder.py"], "c" * 64)
        self.assertEqual(registration["experiment_prefixes"]["from_scratch"],
                         "seq_budget_dev_9600")
        self.assertNotEqual(registration["experiment_prefixes"]["from_scratch"],
                            registration["experiment_prefixes"]["resume"])
        self.assertEqual(registration["panel"]["scenarios"], list(range(90500, 90508)))
        self.assertEqual(registration["panel"]["phase"], "validation")
        self.assertEqual(registration["panel"]["training_seeds"], [137, 251])
        self.assertEqual(registration["decoder_source"]["teacher_sha256"], "a" * 64)
        self.assertTrue(registration["procedure"])
        self.assertTrue(registration["limitations"])
        self.assertIn("90500", registration["no_independent_test"])

    def test_registration_refuses_a_decoder_calibrated_at_another_budget(self):
        with TemporaryDirectory() as temp, self.patched(temp):
            with patch.object(study, "protocol",
                              lambda: copy.deepcopy(frozen_fixture() | {"steps": 4800})):
                with self.assertRaisesRegex(ValueError, "calibrated"):
                    study.registration()

    def test_published_decoder_is_intact_and_live_code_drift_invalidates_reuse(self):
        try:
            frozen = study.protocol()
        except FileNotFoundError as error:
            self.skipTest(f"frozen decoder inputs are unavailable: {error}")
        if not study.DECODER_LOCK.is_file():
            self.skipTest("published frozen decoder register is unavailable")
        # The decoder manifest hashes every Python file in envs/ and utils/,
        # including later experiments. Preserve the original register and
        # check it against the independently stored budget study.
        published = study.read(study.DECODER_LOCK)
        archived = study.read(study.REPORT / "registration.json")
        self.assertTrue(archived["decoder_source"]["frozen_freeze_matches_protocol"])
        self.assertEqual(archived["decoder_source"]["frozen_freeze_sha256"], study.digest(study.DECODER_LOCK))
        self.assertEqual(archived["frozen_sha256"], study.canonical(published))
        self.assertEqual(archived["code_sha256"], study.canonical(archived["code"]))
        self.assertEqual(published["sources"], {p: archived["code"][p] for p in published["sources"]})
        self.assertEqual({k: v for k, v in frozen.items() if k != "sources"},
                         {k: v for k, v in published.items() if k != "sources"})
        registration = study.registration()
        self.assertEqual(registration["decoder_source"]["frozen_freeze_matches_protocol"], frozen == published)
        for path, value in frozen["sources"].items():
            self.assertEqual(value, study.digest(ROOT / path))
        self.assertEqual(registration["common"], frozen["common"])
        self.assertEqual(registration["settings"],
                         {actor: frozen["settings"][actor] for actor in study.ACTORS})
        self.assertEqual(registration["frozen_sha256"], study.canonical(frozen))
        self.assertEqual(registration["code"]["scripts/compare_sequential_budgets.py"],
                         study.digest(Path(study.__file__)))
        if frozen != published:
            with TemporaryDirectory() as temp, patch.object(study, "STUDY", Path(temp)):
                (Path(temp) / "freeze.json").write_text(json.dumps(archived), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Frozen registration differs"):
                    study.locked()

    def test_conflicting_registration_is_never_overwritten(self):
        with TemporaryDirectory() as temp, self.patched(temp):
            report_path = Path(temp) / "report/registration.json"
            report_path.parent.mkdir(parents=True)
            report_path.write_text(json.dumps({"foreign": True}), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "another study"):
                study.freeze()
            self.assertFalse((Path(temp) / "study/freeze.json").exists())
            self.assertEqual(json.loads(report_path.read_text(encoding="utf8")),
                             {"foreign": True})

    def test_freeze_is_idempotent_and_locked_detects_changes(self):
        with TemporaryDirectory() as temp, self.patched(temp):
            registration = study.freeze()
            self.assertEqual(study.freeze(), registration)
            self.assertEqual(study.locked(), registration)
            study_path = Path(temp) / "study/freeze.json"
            original = json.loads(study_path.read_text(encoding="utf8"))
            study_path.write_text(json.dumps({"tampered": True}), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "never overwritten"):
                study.locked()
            with self.assertRaisesRegex(ValueError, "another study"):
                study.freeze()
            self.assertEqual(json.loads(study_path.read_text(encoding="utf8")),
                             {"tampered": True})
            study_path.write_text(json.dumps(original), encoding="utf8")
            with patch.object(study, "protocol",
                              lambda: copy.deepcopy(frozen_fixture() | {"policy": "changed"})):
                with self.assertRaisesRegex(ValueError, "never overwritten"):
                    study.locked()
                with self.assertRaisesRegex(ValueError, "another study"):
                    study.freeze()
            self.assertEqual(json.loads(study_path.read_text(encoding="utf8")), original)

    def test_run_and_report_require_the_freeze_first(self):
        with TemporaryDirectory() as temp, self.patched(temp):
            fake = FakeRunCell(Path(temp) / "results")
            with patch.object(study, "run_cell", fake):
                with self.assertRaises(FileNotFoundError):
                    study.run_stage(1)
                with self.assertRaises(FileNotFoundError):
                    study.report_stage()
        self.assertEqual(fake.calls, [])

    def test_verify_evaluation_rejects_foreign_cells_and_blind_panels(self):
        registration = identity_registration()
        with TemporaryDirectory() as temp:
            run_dir = Path(temp) / "seq_budget_dev_9600_v0_track_mlp_s137" / "run1"
            config = cell_config(COMMON | MATCHED, "track_mlp", 0, 137, 9600, "seq_budget_dev_9600")
            valid = make_evaluation(config, run_dir)
            study.verify_evaluation(registration, valid, "track_mlp", 0, 137, "from_scratch")
            mutations = [
                lambda e: e.update(evaluation_phase="test"),
                lambda e: e.update(evaluation_seeds=list(range(107500, 107508))),
                lambda e: e.update(evaluation_seeds=list(range(93000, 93008))),
                lambda e: e.update(horizon=100),
                lambda e: e.update(objective_seconds=50.0),
                lambda e: e.update(independent_test=True),
                lambda e: e["config"].update(num_env_steps=19200),
                lambda e: e["config"].update(experiment_name="other_experiment"),
                lambda e: e["config"].update(gamma=0.5),
                lambda e: e.update(run_dir=str(Path(e["run_dir"]).parent.parent / "other" / "run1")),
                lambda e: e["scenarios"].reverse(),
                lambda e: e["scenarios"][0].update(decision_steps=199),
                lambda e: e["evaluation_protocol"].update(phase="test"),
                lambda e: e["evaluation_protocol"].update(seeds=list(range(107500, 107508))),
            ]
            for index, mutate in enumerate(mutations):
                candidate = copy.deepcopy(valid)
                mutate(candidate)
                with self.assertRaises(ValueError, msg=f"mutation {index} was accepted"):
                    study.verify_evaluation(registration, candidate, "track_mlp", 0, 137, "from_scratch")

    def test_verify_decoded_requires_matching_training_evaluation(self):
        registration = identity_registration()
        with TemporaryDirectory() as temp:
            run_dir = Path(temp) / "seq_budget_dev_9600_v0_track_mlp_s137" / "run1"
            config = cell_config(COMMON | MATCHED, "track_mlp", 0, 137, 9600, "seq_budget_dev_9600")
            evaluation = make_evaluation(config, run_dir)
            valid = decoded_fixture(evaluation)
            study.verify_decoded(registration, valid, evaluation, "track_mlp", 0, 137, "from_scratch")
            cases = []
            candidate = copy.deepcopy(valid)
            candidate["config"]["num_env_steps"] = 19200
            cases.append(candidate)
            candidate = copy.deepcopy(valid)
            candidate["run_dir"] = str(Path(temp) / "other" / "run1")
            cases.append(candidate)
            candidate = copy.deepcopy(valid)
            candidate["evaluation_protocol"]["test_protocol_id"] = "different"
            cases.append(candidate)
            candidate = copy.deepcopy(valid)
            candidate["scenarios"][2]["initial_state_digest"] = "different"
            cases.append(candidate)
            candidate = copy.deepcopy(valid)
            candidate["scenarios"][2]["decision_steps"] = 199
            cases.append(candidate)
            candidate = copy.deepcopy(valid)
            candidate["sum_rate_mbps"] += 1.0
            cases.append(candidate)
            for candidate in cases:
                with self.assertRaises(ValueError):
                    study.verify_decoded(registration, candidate, evaluation, "track_mlp", 0, 137, "from_scratch")

    def test_curve_and_resume_checks(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            first_dir = root / "seq_budget_dev_9600_v0_track_mlp_s137/run1"
            second_dir = root / "seq_budget_dev_19200_v0_track_mlp_s137/run1"
            first_config = cell_config(COMMON | MATCHED, "track_mlp", 0, 137, 9600,
                                       "seq_budget_dev_9600")
            first_config["resume_training_state"] = None
            first = make_evaluation(first_config, first_dir)
            state = first_dir / "models/training_state.pt"
            state.parent.mkdir(parents=True)
            state.write_bytes(b"state")
            (first_dir / "config.json").parent.mkdir(parents=True, exist_ok=True)
            (first_dir / "config.json").write_text(json.dumps(first_config), encoding="utf8")
            write_curve(first_dir / "logs/curve.csv",
                        [(step, str(1000.0 + 0.01 * step)) for step in range(400, 9601, 400)])
            second_config = cell_config(COMMON | MATCHED, "track_mlp", 0, 137, 19200,
                                        "seq_budget_dev_19200")
            second_config["resume_training_state"] = str(state)
            second = make_evaluation(second_config, second_dir)
            second_dir.mkdir(parents=True)
            (second_dir / "config.json").write_text(json.dumps(second_config), encoding="utf8")
            prefix = [(step, str(1000.0 + 0.01 * step)) for step in range(400, 9601, 400)]
            full = prefix + [(step, str(2000.0 + 0.01 * step)) for step in range(10000, 19201, 400)]
            write_curve(second_dir / "logs/curve.csv", full)
            checks = study.resume_checks("track_mlp", 0, 137, first, second)
            self.assertEqual((checks["prefix_rows"], checks["full_rows"]), (24, 48))
            self.assertEqual((checks["prefix_last_step"], checks["full_last_step"]), (9600, 19200))
            self.assertEqual(checks["config_differences"],
                             ["experiment_name", "num_env_steps", "resume_training_state"])
            # An indirect continuation (interrupted 19,200-step rerun) is still accepted.
            intermediate = root / "seq_budget_dev_19200_v0_track_mlp_s137/run0"
            (intermediate / "models").mkdir(parents=True)
            (intermediate / "models/training_state.pt").write_bytes(b"partial")
            (intermediate / "config.json").write_text(
                json.dumps(second_config | {"resume_training_state": str(state)}), encoding="utf8")
            (second_dir / "config.json").write_text(
                json.dumps(second_config | {"resume_training_state":
                                            str(intermediate / "models/training_state.pt")}),
                encoding="utf8")
            study.resume_checks("track_mlp", 0, 137, first, second)
            # Broken prefix, wrong final step, missing state and extra configuration drift all fail.
            write_curve(second_dir / "logs/curve.csv", full[:10] + [("10001", "0")] + full[11:])
            with self.assertRaisesRegex(ValueError, "prefix"):
                study.resume_checks("track_mlp", 0, 137, first, second)
            write_curve(second_dir / "logs/curve.csv", full[:-1])
            with self.assertRaisesRegex(ValueError, "prefix"):
                study.resume_checks("track_mlp", 0, 137, first, second)
            write_curve(second_dir / "logs/curve.csv", full)
            drifted = copy.deepcopy(second)
            drifted["config"]["gamma"] = 0.9
            with self.assertRaisesRegex(ValueError, "unexpected settings"):
                study.resume_checks("track_mlp", 0, 137, first, drifted)
            (second_dir / "config.json").write_text(json.dumps(second_config), encoding="utf8")
            state.unlink()
            with self.assertRaisesRegex(ValueError, "training state"):
                study.resume_checks("track_mlp", 0, 137, first, second)

    def test_decoded_cache_is_reused_and_reverified(self):
        registration = identity_registration()
        with TemporaryDirectory() as temp:
            with patch.object(study, "STUDY", Path(temp) / "study"):
                run_dir = Path(temp) / "results/seq_budget_dev_9600_v0_track_mlp_s137/run1"
                config = cell_config(COMMON | MATCHED, "track_mlp", 0, 137, 9600,
                                     "seq_budget_dev_9600")
                evaluation = make_evaluation(config, run_dir)
                decode = FakeDecode()
                with patch.object(study, "decoded_panel", decode):
                    first = study.decoded_cell(registration, evaluation, "track_mlp", 0, 137, "from_scratch")
                self.assertEqual(decode.calls, 1)
                path = study.decoded_path("from_scratch", "track_mlp", 0, 137)
                self.assertTrue(path.is_file())
                with patch.object(study, "decoded_panel",
                                  side_effect=AssertionError("cache should avoid decoding")):
                    second = study.decoded_cell(registration, evaluation, "track_mlp", 0, 137, "from_scratch")
                self.assertEqual(second["sum_rate_mbps"], first["sum_rate_mbps"])
                cached = json.loads(path.read_text(encoding="utf8"))
                cached["config"]["num_env_steps"] = 19200
                path.write_text(json.dumps(cached), encoding="utf8")
                with self.assertRaises(ValueError):
                    study.decoded_cell(registration, evaluation, "track_mlp", 0, 137, "from_scratch")

    def test_full_pipeline_runs_from_temp_fixture_then_caches(self):
        with TemporaryDirectory() as temp, self.patched(temp):
            root = Path(temp)
            fake = FakeRunCell(root / "results")
            decode = FakeDecode()
            with patch.object(study, "run_cell", fake), patch.object(study, "decoded_panel", decode):
                registration = study.freeze()
                results = study.run_stage(2)
                self.assertEqual(len(results), 16)
                self.assertEqual(len(fake.calls), 32)
                self.assertEqual(decode.calls, 32)
                starts = [call for call in fake.calls if call[1] == 9600]
                resumes = [call for call in fake.calls if call[1] == 19200]
                self.assertEqual((len(starts), len(resumes)), (16, 16))
                self.assertTrue(all("resume_training_state" not in call[2] for call in starts))
                self.assertTrue(all(Path(call[2]["resume_training_state"]).name == "training_state.pt"
                                    for call in resumes))
                summary = study.report_stage()
                expected_gain = [25.0 + speed for speed in study.SPEEDS]
                for actor in study.ACTORS:
                    contrast = summary["contrasts"][actor]
                    np.testing.assert_allclose(contrast["gain_mbps"], expected_gain)
                    self.assertEqual(contrast["phase"], "validation")
                    self.assertEqual(contrast["scenario_seeds"], list(study.SCENES))
                    self.assertEqual(len(contrast["per_seed_change_mbps"]["0"]), 2)
                self.assertEqual(summary["counts"],
                                 {"cells": 16, "evaluations": 32, "decoded_panels": 32,
                                  "paired_scenarios": 128})
                self.assertEqual(summary["frozen_sha256"], registration["frozen_sha256"])
                self.assertEqual(summary["code_sha256"], registration["code_sha256"])
                self.assertEqual(summary["registration_sha256"],
                                 study.digest(root / "report/registration.json"))
                self.assertEqual(summary["steps"], list(study.PROCEDURE))
                self.assertEqual(summary["limitations"], list(study.LIMITATIONS))
                curves = [check for group in summary["training_curves"].values()
                          for check in group.values()]
                self.assertEqual(len(curves), 16)
                self.assertTrue(all(check["prefix_rows"] == 24 and check["full_rows"] == 48
                                    for check in curves))
                paired_path = root / "report/paired.csv"
                with paired_path.open(encoding="utf8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 128)
                self.assertEqual(set(rows[0]), {"actor", "speed", "train_seed", "scenario",
                                               "training_steps_before", "training_steps_after",
                                               "decision_steps", "objective_seconds",
                                               "before_mbps", "after_mbps", "change_mbps"})
                self.assertEqual({row["actor"] for row in rows}, set(study.ACTORS))
                self.assertTrue(all(row["training_steps_before"] == "9600"
                                    and row["training_steps_after"] == "19200" for row in rows))
                sample = rows[0]
                self.assertAlmostEqual(float(sample["after_mbps"]) - float(sample["before_mbps"]),
                                       float(sample["change_mbps"]), places=9)
                report_text = (root / "report/report.md").read_text(encoding="utf8")
                for token in ("Frozen initial sequential decoder", "9,600", "19,200",
                              "## Checks", "## Procedure", "## Limitations", "90500",
                              "paired.csv", "registration.json"):
                    self.assertIn(token, report_text)
                self.assertNotEqual(summary["experiment_prefixes"]["from_scratch"],
                                    summary["experiment_prefixes"]["resume"])
                self.assertEqual(summary["panel"]["phase"], "validation")
                summary_text = (root / "report/summary.json").read_text(encoding="utf8")
                report_before = (root / "report/report.md").read_text(encoding="utf8")
                # Cached reruns do not repeat training or decoding and are idempotent.
                study.run_stage(2)
                self.assertEqual(len(fake.calls), 32)
                self.assertEqual(decode.calls, 32)
                again = study.report_stage()
                self.assertEqual(again, summary)
                self.assertEqual((root / "report/summary.json").read_text(encoding="utf8"),
                                 summary_text)
                self.assertEqual((root / "report/report.md").read_text(encoding="utf8"),
                                 report_before)

    def test_main_rejects_nonpositive_jobs(self):
        with patch.object(sys, "argv", ["compare_sequential_budgets.py", "run", "--jobs", "0"]):
            with self.assertRaises(SystemExit):
                study.main()

    def test_main_freeze_dispatch_writes_both_locks(self):
        with TemporaryDirectory() as temp, self.patched(temp), \
                patch.object(sys, "argv", ["compare_sequential_budgets.py", "freeze"]):
            study.main()
            self.assertTrue((Path(temp) / "study/freeze.json").is_file())
            self.assertTrue((Path(temp) / "report/registration.json").is_file())


if __name__ == "__main__":
    unittest.main()
