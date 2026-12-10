#!/usr/bin/env python
"""Evaluate the two registered baselines on the frozen initial sequential-decoder panel.

The run directory must contain ``freeze.json`` and, for each speed, the original
Actor evaluation at::

    base/v{0,5,15,30}/original_s593/evaluation.json

The freeze is validated before any evaluation:

* scenarios == 107500..107519 (twenty independent scenes);
* seeds == [593, 661, 743, 829, 947];
* speeds == [0, 5, 15, 30].

For every speed and every one of the twenty scenes, this script evaluates:

* the calibrated fixed action: CB_L5 at 0/5/15 m/s, NC at 30 m/s;
* the existing strong causal Monte-Carlo coordinate-search planner through
  ``scripts.evaluate_paper_channel_search.evaluate`` (eight channel draws,
  one round, independent fixed RNG, 271 profiles).

The fix baseline uses the supplied base evaluation when it already consists of
the calibrated fixed action; otherwise the same 200-step fixed trajectory is
rolled out from the base configuration (the format expected by the existing
``planner.evaluate``).  Both baselines are checked for scene digest and exactly
6000 UE decisions per scene.

Each completed scene is persisted immediately in ``run/baselines.json`` so an
interrupted run resumes without repeating finished records.  The final file has
top-level ``planner`` and ``fixed`` mappings keyed by string speed
(``"0"``, ``"5"``, ``"15"``, ``"30"``), each containing an evaluation-like cell
that can be paired with ``report_paper_pairs.compute``.  Per-scene records,
action shares and decision latency are retained alongside the panels.

Run from the repository root (the caller is responsible for executing the real
panel; this script does not open the blind test or start training):

    .\.venv\Scripts\python.exe .\scripts\confirm_sequential_baselines.py --run <panel-dir>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()

import numpy as np  # noqa: E402

SPEEDS = (0, 5, 15, 30)
SCENES = tuple(range(107500, 107520))
SEEDS = (593, 661, 743, 829, 947)
ANCHORS = {0: "CB_L5", 5: "CB_L5", 15: "CB_L5", 30: "NC"}
HORIZON = 200
OBJECTIVE_SECONDS = 100.0
DECISIONS = 30 * 200
ACTION_NAMES = ("JT_L2", "JT_L3", "JT_L4", "JT_L5", "CB_L2", "CB_L3", "CB_L4",
                "CB_L5", "NC")
BASELINES_NAME = "baselines.json"


class BaselineError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BaselineError(message)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    temporary.replace(path)


def validate_freeze(run: Path) -> dict:
    freeze_path = run / "freeze.json"
    require(freeze_path.is_file(), f"missing freeze file: {freeze_path}")
    freeze = read_json(freeze_path)
    require(list(freeze.get("scenarios", ())) == list(SCENES),
            "freeze.json scenarios must be 107500-107519")
    require(list(freeze.get("seeds", ())) == list(SEEDS),
            "freeze.json seeds must be [593, 661, 743, 829, 947]")
    require(list(freeze.get("speeds", ())) == list(SPEEDS),
            "freeze.json speeds must be [0, 5, 15, 30]")
    if "steps" in freeze:
        require(int(freeze["steps"]) == 9600, "expected 9600 training steps")
    if "horizon" in freeze:
        require(int(freeze["horizon"]) == HORIZON, "freeze.json horizon must be 200")
    return freeze


def load_base(run: Path, speed: int) -> tuple[dict, Path]:
    path = run / "base" / f"v{speed}" / "original_s593" / "evaluation.json"
    require(path.is_file(), f"missing base evaluation for v{speed}: {path}")
    evaluation = read_json(path)
    require(evaluation.get("evaluation_phase") == "test",
            f"base v{speed}: expected the frozen test phase")
    require(evaluation.get("evaluation_seeds") == list(SCENES),
            f"base v{speed}: evaluation seeds must be 107500-107519")
    require(int(evaluation.get("horizon", -1)) == HORIZON
            and float(evaluation.get("objective_seconds", -1)) == OBJECTIVE_SECONDS,
            f"base v{speed}: expected 200 steps / 100 seconds")
    config = evaluation.get("config") or {}
    require(int(config.get("ue_speed", -1)) == speed,
            f"base v{speed}: config speed does not match the path")
    scenarios = evaluation.get("scenarios") or []
    require(len(scenarios) == len(SCENES), f"base v{speed}: expected twenty scenarios")
    require([int(scene["scenario_seed"]) for scene in scenarios] == list(SCENES),
            f"base v{speed}: scenario order differs")
    seen = set()
    for scene in scenarios:
        sid = int(scene["scenario_seed"])
        require(sid not in seen, f"base v{speed}: duplicate scene {sid}")
        seen.add(sid)
        digest = scene.get("initial_state_digest", "")
        require(len(digest) == 64, f"base v{speed} scene {sid}: malformed digest")
        finite(scene.get("sum_rate_mbps"), f"base v{speed} scene {sid}: rate")
        validate_actions(scene.get("joint_action_counts"), f"base v{speed} scene {sid}")
    return evaluation, path


def finite(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise BaselineError(f"{label}: invalid number {value!r}") from error
    require(math.isfinite(number), f"{label}: number must be finite")
    return number


def validate_actions(counts, label: str) -> dict:
    require(isinstance(counts, dict) and set(counts) == set(ACTION_NAMES),
            f"{label}: expected nine joint action counts")
    normalized = {}
    for name in ACTION_NAMES:
        value = counts[name]
        require(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
                f"{label}: action count {name} must be a non-negative integer")
        normalized[name] = int(value)
    require(sum(normalized.values()) == DECISIONS,
            f"{label}: action counts must sum to {DECISIONS}")
    return normalized


def fixed_counts(anchor: str) -> dict:
    return {name: DECISIONS if name == anchor else 0 for name in ACTION_NAMES}


def base_is_fixed(evaluation: dict, anchor: str) -> bool:
    target = fixed_counts(anchor)
    for scene in evaluation["scenarios"]:
        if validate_actions(scene.get("joint_action_counts"), "base") != target:
            return False
    return True


def fixed_trajectory(evaluation: dict, scene: dict, anchor: str) -> tuple[float, float]:
    """Roll out the calibrated fixed action from the base evaluation config."""
    try:
        from argparse import Namespace
        from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest, resolve_fixed_action
    except Exception as error:  # pragma: no cover - dependency failure is reported clearly
        raise BaselineError(f"cannot import fixed-action evaluator: {error}") from error
    config = dict(evaluation["config"])
    config["seed"] = int(scene["scenario_seed"])
    env = IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**config))
    env.reset()
    actual = initial_state_digest(env)
    require(actual == scene["initial_state_digest"],
            f"fixed v{config.get('ue_speed')} scene{int(scene['scenario_seed'])}: digest mismatch")
    _, action = resolve_fixed_action(env, anchor)
    encoded = np.eye(9, dtype=np.float32)[[action]*env.num_agent]
    rates = []
    started = time.perf_counter()
    for _ in range(HORIZON):
        _, _, _, infos = env.step(encoded)
        rates.append(sum(float(item["inst_rate"]) for item in infos) / 1e6)
    return float(np.mean(rates)), time.perf_counter() - started


def planner_scene(evaluation: dict, scene: dict, anchor: str, fixed_rate: float) -> dict:
    """Call the registered strong planner on one fixed-anchor scene."""
    try:
        from scripts.evaluate_paper_channel_search import evaluate as planner_evaluate
    except Exception as error:  # pragma: no cover
        raise BaselineError(f"cannot import planner evaluator: {error}") from error
    # planner.evaluate uses s["sum_rate_mbps"] as the fixed baseline against
    # which it reports the planner gain.  The base file may contain the
    # original Actor rather than the calibrated fixed action, so replace that
    # one field after the fixed trajectory has been established.
    fixed_scene = dict(scene)
    fixed_scene["sum_rate_mbps"] = float(fixed_rate)
    row = planner_evaluate(evaluation, fixed_scene, anchor)
    require(int(row["scenario"]) == int(scene["scenario_seed"]),
            f"planner scene{scene['scenario_seed']}: scenario mismatch")
    require(row["initial_digest"] == scene["initial_state_digest"],
            f"planner scene{scene['scenario_seed']}: digest mismatch")
    rates = finite(row.get("planner_mbps"), "planner rate")
    fixed = finite(row.get("fixed_mbps"), "planner fixed rate")
    require(abs(fixed - float(fixed_rate)) <= 1e-8,
            f"planner scene{scene['scenario_seed']}: fixed baseline rate mismatch")
    counts = validate_actions({name: int(row[name]) for name in ACTION_NAMES},
                              f"planner scene{scene['scenario_seed']}")
    return {
        "speed": int(row["speed"]), "scene": int(row["scenario"]),
        "digest": row["initial_digest"], "fixed_action": anchor,
        "planner_mbps": rates, "fixed_mbps": fixed,
        "gain_mbps": rates - fixed,
        "mean_decision_s": finite(row["mean_decision_s"], "planner mean decision"),
        "p95_decision_s": finite(row["p95_decision_s"], "planner p95 decision"),
        "within_500ms": int(row["within_500ms"]),
        "action_counts": counts,
        "action_share": {name: counts[name] / DECISIONS for name in ACTION_NAMES},
    }


def fixed_scene(evaluation: dict, scene: dict, anchor: str) -> dict:
    sid = int(scene["scenario_seed"])
    rate, elapsed = fixed_trajectory(evaluation, scene, anchor)
    counts = fixed_counts(anchor)
    require(len(scene["initial_state_digest"]) == 64, f"fixed scene{sid}: malformed digest")
    return {
        "speed": int(evaluation["config"]["ue_speed"]), "scene": sid,
        "digest": scene["initial_state_digest"], "fixed_action": anchor,
        "fixed_mbps": rate, "rollout_seconds": elapsed,
        "action_counts": counts,
        "action_share": {name: counts[name] / DECISIONS for name in ACTION_NAMES},
    }


def record_key(panel: str, speed: int, scene: int) -> str:
    return f"{panel}:{speed}:{scene}"


def existing_records(payload: dict) -> dict:
    records = payload.get("records")
    require(isinstance(records, dict), "existing baselines.json has no records map")
    return records


def validate_record(record: dict, base: dict, speed: int, scene: int, panel: str) -> None:
    source = next((item for item in base["scenarios"]
                   if int(item["scenario_seed"]) == scene), None)
    require(source is not None, f"base missing scene {scene}")
    require(record.get("digest") == source["initial_state_digest"],
            f"{panel} v{speed} scene{scene}: digest differs from base")
    counts = validate_actions(record.get("action_counts"), f"{panel} v{speed} scene{scene}")
    require(int(record["scene"]) == scene and int(record["speed"]) == speed,
            f"{panel} v{speed} scene{scene}: record key differs")
    if panel == "planner":
        finite(record.get("planner_mbps"), f"{panel} v{speed} scene{scene}: rate")
        finite(record.get("fixed_mbps"), f"{panel} v{speed} scene{scene}: fixed rate")
    else:
        finite(record.get("fixed_mbps"), f"{panel} v{speed} scene{scene}: rate")


def panel_cell(base: dict, speed: int, records: dict, panel: str) -> dict:
    scenarios = []
    for source in base["scenarios"]:
        sid = int(source["scenario_seed"])
        record = records[panel][record_key(panel, speed, sid)]
        scenarios.append({
            "scenario_seed": sid, "initial_state_digest": record["digest"],
            "decision_steps": HORIZON, "joint_action_counts": record["action_counts"],
            "sum_rate_mbps": float(record["planner_mbps"] if panel == "planner"
                                    else record["fixed_mbps"]),
        })
    cell = {k:base[k] for k in ("config","evaluation_protocol","evaluation_phase",
                                "evaluation_seeds","horizon","objective_seconds")}
    cell.update(policy_type="heuristic",policy_label=panel)
    cell["scenarios"] = scenarios
    cell["sum_rate_mbps"] = float(np.mean([item["sum_rate_mbps"] for item in scenarios]))
    return cell


def state_payload(run: Path, freeze: dict, records: dict, complete: bool) -> dict:
    payload = {
        "run": str(run),
        "freeze": freeze,
        "anchors": {str(speed): anchor for speed, anchor in ANCHORS.items()},
        "planner": {},
        "fixed": {},
        "records": records,
        "complete": complete,
        "method": {
            "fixed": "calibrated fixed action: 0/5/15 CB_L5, 30 NC; 200 steps / 100 s",
            "planner": "scripts.evaluate_paper_channel_search.evaluate; 8 draws, 1 round, 271 profiles, fixed RNG 56179",
            "decisions_per_scene": DECISIONS,
            "aggregation": "scene records retained; final cells carry twenty paired scenarios",
        },
    }
    if complete:
        for speed in SPEEDS:
            base, _ = load_base(run, speed)
            for panel in ("planner", "fixed"):
                payload[panel][str(speed)] = panel_cell(base, speed, records, panel)
    return payload


def run_panel(run: Path) -> dict:
    run = run.resolve()
    freeze = validate_freeze(run)
    path = run / BASELINES_NAME
    payload = read_json(path) if path.is_file() else {
        "run": str(run), "freeze": freeze,
        "records": {"planner": {}, "fixed": {}},
    }
    require(payload.get("run") == str(run), "existing baselines.json belongs to another run")
    require(payload.get("freeze") == freeze, "existing baselines.json used another freeze")
    records = existing_records(payload)
    for panel in ("planner", "fixed"):
        records.setdefault(panel, {})
    bases = {speed: load_base(run, speed) for speed in SPEEDS}
    total = len(SPEEDS) * len(SCENES) * 2
    completed = sum(len(records[panel]) for panel in ("planner", "fixed"))
    print(f"resume: {completed}/{total} scene-panel records", flush=True)
    try:
        for speed in SPEEDS:
            base, _ = bases[speed]
            anchor = ANCHORS[speed]
            for scene in base["scenarios"]:
                sid = int(scene["scenario_seed"])
                fixed_key = record_key("fixed", speed, sid)
                existing_fixed = records["fixed"].get(fixed_key)
                if existing_fixed is not None:
                    try:
                        validate_record(existing_fixed, base, speed, sid, "fixed")
                    except BaselineError:
                        records["fixed"].pop(fixed_key, None)
                    else:
                        fixed_record = existing_fixed
                if existing_fixed is None or fixed_key not in records["fixed"]:
                    print(f"fixed v{speed} scene{sid}", flush=True)
                    fixed_record = fixed_scene(base, scene, anchor)
                    validate_record(fixed_record, base, speed, sid, "fixed")
                    records["fixed"][fixed_key] = fixed_record
                    write_json(path, state_payload(run, freeze, records, False))
                fixed_rate = float(fixed_record["fixed_mbps"])

                planner_key = record_key("planner", speed, sid)
                existing_planner = records["planner"].get(planner_key)
                if existing_planner is not None:
                    try:
                        validate_record(existing_planner, base, speed, sid, "planner")
                    except BaselineError:
                        records["planner"].pop(planner_key, None)
                    else:
                        continue
                print(f"planner v{speed} scene{sid}", flush=True)
                planner_record = planner_scene(base, scene, anchor, fixed_rate)
                validate_record(planner_record, base, speed, sid, "planner")
                records["planner"][planner_key] = planner_record
                write_json(path, state_payload(run, freeze, records, False))
        complete = all(len(records[panel]) == len(SPEEDS) * len(SCENES)
                       for panel in ("planner", "fixed"))
        write_json(path, state_payload(run, freeze, records, complete))
        require(complete, "baseline evaluation incomplete")
        print(f"wrote {path}: 4 speeds x 20 scenes x 2 panels", flush=True)
        return payload
    except Exception:
        # Preserve every finished scene for the next invocation.
        write_json(path, state_payload(run, freeze, records, False))
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    try:
        run_panel(args.run)
        return 0
    except BaselineError as error:
        print(f"[confirm-sequential-baselines] ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
