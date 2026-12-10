#!/usr/bin/env python
"""Collect the AP-count / 100-second Sum Rate development sweep.

This is a focused data-collection driver.  It evaluates the frozen, confirmed
15 m/s policies at 10, 20, 30, 40 and 50 APs using the existing evaluator:

    evaluate_iicms.py

No model code, training code, or existing results are modified.  The runner is
CPU-only and uses at most three independent evaluator processes.

Policies (six):
    transformer       frozen confirmed Transformer, first confirmed seed 101
    matched_mlp       frozen matched MLP, first confirmed seed 101
    paper_mappo       frozen paper MAPPO/original Actor, first confirmed seed 101
    fixed_CB_L5       fixed action CB_L5
    fixed_NC          fixed action NC
    fixed_JT_L2       fixed action JT_L2

Only the first of the five confirmation seeds (101, 211, 307, 419, 523) is used
for this scaling-generalization curve; this is recorded in the registration and
is not a five-seed estimate.  Development scenes are 90500-90507, 200 steps /
100 seconds, 30 UEs, four antennas per AP and 20 MHz.

Outputs (resumable):
    reports/paper-mobile/figure-sweeps/ap-scenes.csv
    reports/paper-mobile/figure-sweeps/ap-registration.json

Run from the repository root:
    .\.venv\Scripts\python.exe .\scripts\collect_figure_ap_sweep.py --jobs 3

If the frozen network rejects an AP-count override because its observation
geometry changed, that policy/AP cell is marked ``unsupported`` and the other
cells continue.  ``jt_dedup_mbps`` is the delivered per-UE sum rate (JT payload
counted once), i.e. the evaluation's ``sum_rate_mbps``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "paper-mobile" / "figure-sweeps"
SCENES_CSV = OUT / "ap-scenes.csv"
REGISTRATION = OUT / "ap-registration.json"
EVALUATOR = ROOT / "evaluate_iicms.py"
SPEED = 15
SEEDS = (101, 211, 307, 419, 523)
SEED_USED = 101
SCENES = tuple(range(90500, 90508))
APS = (10, 20, 30, 40, 50)
HORIZON = 200
OBJECTIVE_SECONDS = 100.0
NUM_UES = 30
ANTENNAS_PER_AP = 4
BANDWIDTH_MHZ = 20
FIELDS = (
    "policy", "policy_kind", "aps", "speed_mps", "scene", "seed", "training_seed",
    "horizon", "objective_seconds", "digest", "jt_dedup_mbps", "sum_rate_mbps",
    "data_fronthaul_mbps", "num_ues", "antennas_per_ap", "bandwidth_mhz",
    "wall_seconds", "policy_label",
)
POLICIES = (
    ("transformer", "learned", ROOT / "results" / "IICMSMobility" / "PaperMobile" / "mappo" /
     "final_92f8eaafc694_transformer_v15_transformer_s101" / "run1", None),
    ("matched_mlp", "learned", ROOT / "results" / "IICMSMobility" / "PaperMobile" / "mappo" /
     "final_92f8eaafc694_track_mlp_v15_track_mlp_s101" / "run1", None),
    ("paper_mappo", "learned", ROOT / "results" / "IICMSMobility" / "PaperMobile" / "mappo" /
     "final_92f8eaafc694_original_v15_original_s101" / "run1", None),
    ("fixed_CB_L5", "fixed", ROOT / "results" / "IICMSMobility" / "PaperMobile" / "mappo" /
     "final_92f8eaafc694_transformer_v15_transformer_s101" / "run1", "CB_L5"),
    ("fixed_NC", "fixed", ROOT / "results" / "IICMSMobility" / "PaperMobile" / "mappo" /
     "final_92f8eaafc694_transformer_v15_transformer_s101" / "run1", "NC"),
    ("fixed_JT_L2", "fixed", ROOT / "results" / "IICMSMobility" / "PaperMobile" / "mappo" /
     "final_92f8eaafc694_transformer_v15_transformer_s101" / "run1", "JT_L2"),
)


class CollectorError(RuntimeError):
    pass


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf8")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    temporary = SCENES_CSV.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (
                item["policy"], int(item["aps"]), int(item["scene"]))):
            writer.writerow({field: row[field] for field in FIELDS})
    temporary.replace(SCENES_CSV)


def read_rows() -> list[dict]:
    if not SCENES_CSV.is_file():
        return []
    with SCENES_CSV.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or set(reader.fieldnames) != set(FIELDS):
            raise CollectorError("existing ap-scenes.csv has unexpected fields")
        rows = list(reader)
    seen = set()
    for row in rows:
        key = (row["policy"], int(row["aps"]), int(row["scene"]))
        if key in seen:
            raise CollectorError(f"duplicate resumed row {key}")
        seen.add(key)
    return rows


def initial_registration() -> dict:
    return {
        "figure": "AP count vs 100-second delivered Sum Rate",
        "speed_mps": SPEED,
        "aps": list(APS),
        "scenes": list(SCENES),
        "horizon": HORIZON,
        "objective_seconds": OBJECTIVE_SECONDS,
        "num_ues": NUM_UES,
        "antennas_per_ap": ANTENNAS_PER_AP,
        "bandwidth_mhz": BANDWIDTH_MHZ,
        "cluster_sizes": "2,3,4,5",
        "confirmed_training_seeds": list(SEEDS),
        "training_seed_used": SEED_USED,
        "seed_selection": ("first of five confirmed seeds; used only to identify the frozen "
                           "checkpoint for the scaling-generalization curve, not a five-seed estimate"),
        "expected_policy_ap_cells": len(POLICIES) * len(APS),
        "expected_scene_rows": len(POLICIES) * len(APS) * len(SCENES),
        "policies": [
            {"name": name, "kind": kind, "run_dir": str(run_dir), "fixed_action": fixed}
            for name, kind, run_dir, fixed in POLICIES
        ],
        "method": ("frozen confirmed v=15 m/s weights; only num_aps varies, all other physical "
                   "parameters remain at the frozen run configuration"),
        "rate": "jt_dedup_mbps = evaluation sum_rate_mbps; JT payload counted once per UE",
        "status": {},
    }


def merge_status(registration: dict) -> dict:
    registration["status"] = registration.get("status", {})
    return registration


def group_key(policy: str, aps: int) -> str:
    return f"{policy}__{aps}"


def complete_groups(rows: list[dict]) -> set[str]:
    groups = {}
    for row in rows:
        key = group_key(row["policy"], int(row["aps"]))
        groups.setdefault(key, set()).add(int(row["scene"]))
    expected = set(SCENES)
    return {key for key, scenes in groups.items() if scenes == expected}


def command_for(name: str, kind: str, run_dir: Path, fixed: str | None, aps: int,
                out_dir: Path) -> list[str]:
    command = [
        sys.executable, str(EVALUATOR),
        "--run_dir", str(run_dir),
        "--device", "cpu",
        "--episodes", str(len(SCENES)),
        "--horizon", str(HORIZON),
        "--seed_start", str(SCENES[0]),
        "--phase", "validation",
        "--checkpoint", "actor",
        "--ue_speed_override", str(SPEED),
        "--num_aps_override", str(aps),
        "--policy_label", name,
        "--out", str(out_dir),
    ]
    if kind == "fixed":
        command.extend(["--baseline_policy", "fixed", "--fixed_action", fixed])
    return command


def evaluate_group(name: str, kind: str, run_dir: Path, fixed: str | None, aps: int,
                   jobs_dir: Path, seed: int = SEED_USED) -> tuple[str, str, list[dict] | None, str]:
    out_dir = jobs_dir / f"{name}_{aps}"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        result = subprocess.run(command_for(name, kind, run_dir, fixed, aps, out_dir),
                                cwd=ROOT, text=True, capture_output=True, timeout=1800,
                                env={**os.environ, "OMP_NUM_THREADS": "1",
                                     "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
        wall = time.monotonic() - started
        if result.returncode != 0:
            message = (result.stderr or result.stdout or "").strip().splitlines()
            detail = message[-1] if message else f"exit {result.returncode}"
            status = "unsupported" if ("observation dimension" in detail
                                       or "cannot be evaluated zero-shot" in detail) else "failed"
            return name, str(aps), None, f"{status}: {detail}"
        payload = read_json(out_dir / "run1.json")
        if int(payload["config"]["seed"]) != seed:
            raise CollectorError("training seed differs from requested checkpoint")
        scenarios = payload.get("scenarios") or []
        if len(scenarios) != len(SCENES):
            return name, str(aps), None, f"failed: expected {len(SCENES)} scenarios, got {len(scenarios)}"
        if [int(item["scenario_seed"]) for item in scenarios] != list(SCENES):
            return name, str(aps), None, "failed: scenario order or seeds differ"
        env = payload["evaluation_protocol"]["environment_config"]
        if (int(env.get("num_aps", -1)) != aps or int(env.get("num_agents", -1)) != NUM_UES
                or int(env.get("antennas_per_ap", -1)) != ANTENNAS_PER_AP):
            return name, str(aps), None, "failed: environment dimensions differ from registration"
        if float(env.get("ue_speed", -1)) != float(SPEED):
            return name, str(aps), None, "failed: UE speed differs"
        rows = []
        for scenario in scenarios:
            scene = int(scenario["scenario_seed"])
            digest = scenario["initial_state_digest"]
            if len(digest) != 64:
                return name, str(aps), None, f"failed: malformed digest at scene {scene}"
            sum_rate = float(scenario["sum_rate_mbps"])
            if not (sum_rate >= 0.0):
                return name, str(aps), None, f"failed: invalid rate at scene {scene}"
            rows.append({
                "policy": name, "policy_kind": kind, "aps": aps, "speed_mps": SPEED,
                "scene": scene, "seed": seed, "training_seed": seed,
                "horizon": HORIZON, "objective_seconds": OBJECTIVE_SECONDS,
                "digest": digest, "jt_dedup_mbps": sum_rate, "sum_rate_mbps": sum_rate,
                "data_fronthaul_mbps": float(scenario.get("data_fronthaul_mbps", sum_rate)),
                "num_ues": NUM_UES, "antennas_per_ap": ANTENNAS_PER_AP,
                "bandwidth_mhz": BANDWIDTH_MHZ, "wall_seconds": round(wall, 3),
                "policy_label": payload.get("policy_label", name),
            })
        # All scene seeds and digests must be present exactly once.
        if len({row["scene"] for row in rows}) != len(SCENES):
            return name, str(aps), None, "failed: duplicate/missing scene"
        return name, str(aps), rows, f"ok in {wall:.1f}s"
    except subprocess.TimeoutExpired:
        return name, str(aps), None, "failed: evaluator timeout"
    except Exception as error:
        return name, str(aps), None, f"failed: {type(error).__name__}: {error}"
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def validate_final(rows: list[dict], registration: dict) -> dict:
    keys = {(row["policy"], int(row["aps"]), int(row["scene"])) for row in rows}
    expected = {(name, aps, scene) for name, _, _, _ in POLICIES
                for aps in APS for scene in SCENES}
    if keys != expected:
        missing = expected - keys
        extra = keys - expected
        raise CollectorError(f"incomplete sweep: {len(missing)} missing, {len(extra)} extra")
    by_ap_scene = {}
    for row in rows:
        by_ap_scene.setdefault((int(row["aps"]), int(row["scene"])), set()).add(row["digest"])
    mismatched = [key for key, values in by_ap_scene.items() if len(values) != 1]
    if mismatched:
        raise CollectorError(f"digest differs across policies at {mismatched[:5]}")
    registration["completed_policy_aps"] = sorted(complete_groups(rows))
    registration["scene_rows"] = len(rows)
    registration["digest_validation"] = "same AP/scene digest across all policies"
    registration["jt_dedup_validation"] = "jt_dedup_mbps copied from evaluation sum_rate_mbps"
    registration["completed"] = True
    write_json(REGISTRATION, registration)
    return registration


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3, choices=(1, 2, 3),
                        help="parallel evaluator processes; default 3, CPU only")
    args = parser.parse_args()
    print(f"start: output={OUT}, jobs={args.jobs}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    print("output directory ready", flush=True)
    registration = merge_status(read_json(REGISTRATION) if REGISTRATION.is_file()
                                else initial_registration())
    registration.update({"speed_mps": SPEED, "aps": list(APS), "scenes": list(SCENES),
                         "training_seed_used": SEED_USED})
    rows = read_rows()
    print(f"resumed rows: {len(rows)}", flush=True)
    completed = complete_groups(rows)
    print("build jobs directory", flush=True)
    jobs_dir = OUT / f"_work_{time.time_ns()}"
    if jobs_dir.exists():
        shutil.rmtree(jobs_dir)
    jobs_dir.mkdir()
    print(f"jobs directory: {jobs_dir}", flush=True)
    tasks = []
    for name, kind, run_dir, fixed in POLICIES:
        if not (run_dir / "config.json").is_file():
            raise CollectorError(f"missing frozen run: {run_dir}")
        for aps in APS:
            key = group_key(name, aps)
            status = str(registration.get("status", {}).get(key, {}).get("status", ""))
            if key in completed:
                continue
            if status.startswith("unsupported"):
                continue
            tasks.append((name, kind, run_dir, fixed, aps))
    print(f"resume: {len(completed)} complete policy/AP cells, {len(tasks)} to run, "
          f"jobs={args.jobs}", flush=True)
    try:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {
                pool.submit(evaluate_group, name, kind, run_dir, fixed, aps, jobs_dir):
                (name, aps) for name, kind, run_dir, fixed, aps in tasks
            }
            for future in as_completed(futures):
                name, aps, new_rows, message = future.result()
                key = group_key(name, int(aps))
                registration.setdefault("status", {})[key] = {
                    "status": message.split(":", 1)[0] if message.startswith("failed") else
                              message.split(":", 1)[0] if message.startswith("unsupported") else
                              "complete",
                    "message": message,
                    "updated_unix": time.time(),
                }
                if new_rows:
                    rows = [row for row in rows
                            if not (row["policy"] == name and int(row["aps"]) == int(aps))]
                    rows.extend(new_rows)
                    write_csv(rows)
                write_json(REGISTRATION, registration)
                print(f"{key}: {message}", flush=True)
        # Any retryable failed groups remain marked failed; unsupported cells are kept.
        completed = complete_groups(rows)
        if len(completed) == len(POLICIES) * len(APS):
            validate_final(rows, registration)
            print(f"complete: {len(rows)} rows written to {SCENES_CSV}", flush=True)
            return 0
        registration["completed"] = False
        registration["incomplete_cells"] = sorted(
            {group_key(name, aps) for name, _, _, _ in POLICIES for aps in APS} - completed)
        write_json(REGISTRATION, registration)
        print(f"incomplete: {len(completed)}/{len(POLICIES) * len(APS)} policy/AP cells",
              file=sys.stderr, flush=True)
        return 2
    finally:
        shutil.rmtree(jobs_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
