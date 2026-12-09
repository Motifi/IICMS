#!/usr/bin/env python
"""Independent reproducible exporter for the history-difference development run.

The expected run layout is::

    analysis_outputs/paper_mobile/history_difference_<hash>/
      registration.json
      hd_<hash>_dev_0/v{speed}/{actor}_s{seed}/evaluation.json
      hd_<hash>_dev_1/v{speed}/{actor}_s{seed}/evaluation.json

``dev_0``/``dev_1`` are the history-difference switch states.  The exporter
requires all 4 speeds x 2 seeds x 2 actors x 2 switches = 32 complete
evaluation cells, eight validation scenes per cell, 200 steps / 100 s and
9600 registered training steps.  It verifies digests, builds per-scene action
shares (nine joint actions), CSI/fronthaul diagnostics, and uses
``scripts.report_paper_pairs.compute`` for the paired contrasts.  Paper-MAPPO
relative results use the published ``paper-validation-reference.json``.

Outputs only in --out: scene.csv, summary.json, report.md.
No training, blind-test access, or Git operations.

Run:
    .\.venv\Scripts\python.exe .\scripts\export_history_difference.py --run analysis_outputs/paper_mobile/history_difference_33e7d90962bf --out analysis_outputs/paper_mobile/history_difference_export_33e7d90962bf
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from scripts.report_paper_pairs import compute  # noqa: E402

SPEEDS = (0, 5, 15, 30)
SEEDS = (137, 251)
SCENES = tuple(range(90500, 90508))
ACTORS = ("transformer", "track_mlp")
SWITCHES = (0, 1)
STEPS = 9600
ACTION_NAMES = ("JT_L2", "JT_L3", "JT_L4", "JT_L5", "CB_L2", "CB_L3", "CB_L4",
                "CB_L5", "NC")
NUM_AGENTS = 30
DECISION_STEPS = 200
ACTION_TOTAL = NUM_AGENTS * DECISION_STEPS
DIAGNOSTICS = ("air_sum_rate_mbps", "data_fronthaul_mbps", "fronthaul_queue_delay_ms",
               "fronthaul_service_utilization", "csi_age_p95_ms")
OPTIONAL_DIAGNOSTICS = ("fronthaul_queue_ratio", "fronthaul_drop_ratio")
PAPER_REFERENCE = ROOT / "reports" / "paper-mobile" / "development" / "paper-validation-reference.json"


class ExportError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ExportError(message)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def finite(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ExportError(f"{label}: malformed number {value!r}") from error
    require(math.isfinite(number), f"{label}: number must be finite")
    return number


def load_registration(run: Path) -> dict:
    registration = read_json(run / "registration.json")
    require(tuple(registration.get("actors", ())) == ACTORS, "registration actors must be transformer/track_mlp")
    require(set(registration.get("speeds", ())) == set(SPEEDS), "registration speeds must be 0/5/15/30")
    require(tuple(registration.get("seeds", ())) == SEEDS, "registration seeds must be 137/251")
    require(tuple(registration.get("development", ())) == SCENES, "registration scenes must be 90500-90507")
    require(int(registration.get("steps", -1)) == STEPS, "registration steps must be 9600")
    return registration


def derive_hash(run: Path) -> str:
    prefix = "history_difference_"
    require(run.name.startswith(prefix) and len(run.name) > len(prefix),
            "run directory must be named history_difference_<hash>")
    return run.name[len(prefix):]


def validate_evaluation(evaluation: dict, label: str, switch: int, speed: int,
                        actor: str, seed: int) -> None:
    require(evaluation.get("evaluation_phase") == "validation",
            f"{label}: evaluation_phase must be validation")
    require(evaluation.get("evaluation_seeds") == list(SCENES),
            f"{label}: evaluation scenes must be 90500-90507")
    require(int(evaluation.get("horizon", -1)) == DECISION_STEPS
            and float(evaluation.get("objective_seconds", -1)) == 100.0,
            f"{label}: expected 200 steps / 100 seconds")
    config = evaluation.get("config") or {}
    require(int(config.get("num_env_steps", -1)) == STEPS,
            f"{label}: config num_env_steps must be 9600")
    require(int(config.get("paper_history_difference", -1)) == switch,
            f"{label}: config paper_history_difference must be {switch}, "
            f"got {config.get('paper_history_difference')!r}")
    require(int(config.get("ue_speed", -1)) == speed and int(config.get("seed", -1)) == seed
            and config.get("paper_actor") == actor,
            f"{label}: config actor/speed/seed does not match the panel path")
    scenarios = evaluation.get("scenarios") or []
    require(len(scenarios) == 8, f"{label}: expected eight scenarios")
    require([int(scene["scenario_seed"]) for scene in scenarios] == list(SCENES),
            f"{label}: scenario order differs")
    for scene in scenarios:
        require(len(scene.get("initial_state_digest", "")) == 64,
                f"{label}: malformed scenario digest")
        finite(scene.get("sum_rate_mbps"), f"{label}: sum_rate_mbps")


def load_cell(run: Path, hash_value: str, switch: int, speed: int, actor: str, seed: int):
    path = run / f"hd_{hash_value}_dev_{switch}" / f"v{speed}" / f"{actor}_s{seed}" / "evaluation.json"
    require(path.is_file(), f"incomplete history-difference cell: {path.name}")
    evaluation = read_json(path)
    validate_evaluation(evaluation, path.name, switch, speed, actor, seed)
    return evaluation


def validate_cells(cells: dict, paper_by_key: dict) -> None:
    expected = {(switch, speed, actor, seed)
                for switch in SWITCHES for speed in SPEEDS
                for actor in ACTORS for seed in SEEDS}
    require(set(cells) == expected, "expected exactly 32 history-difference evaluation cells")
    for (switch, speed, actor, seed), evaluation in cells.items():
        validate_evaluation(evaluation, f"switch{switch}/v{speed}/{actor}/s{seed}",
                            switch, speed, actor, seed)
    # Digest must be common across switches, actors and seeds for each cell.
    for speed in SPEEDS:
        for scene in SCENES:
            digests = set()
            for switch in SWITCHES:
                for actor in ACTORS:
                    for seed in SEEDS:
                        evaluation = cells[switch, speed, actor, seed]
                        digest = next(s["initial_state_digest"] for s in evaluation["scenarios"]
                                      if int(s["scenario_seed"]) == scene)
                        digests.add(digest)
            require(len(digests) == 1, f"digest disagreement at v{speed} scene{scene}")
    for speed in SPEEDS:
        for seed in SEEDS:
            paper_cell = paper_by_key.get((speed, seed))
            require(paper_cell is not None, f"paper reference missing v{speed} s{seed}")
            for scene in SCENES:
                paper_digest = next(s["initial_state_digest"] for s in paper_cell["scenarios"]
                                    if int(s["scenario_seed"]) == scene)
                actual = next(s["initial_state_digest"] for s in
                              cells[0, speed, "transformer", seed]["scenarios"]
                              if int(s["scenario_seed"]) == scene)
                require(paper_digest == actual, f"paper digest mismatch v{speed} s{seed} scene{scene}")


def validate_and_load(run: Path) -> dict:
    registration = load_registration(run)
    hash_value = derive_hash(run)
    cells = {}
    for switch in SWITCHES:
        for speed in SPEEDS:
            for actor in ACTORS:
                for seed in SEEDS:
                    cells[switch, speed, actor, seed] = load_cell(
                        run, hash_value, switch, speed, actor, seed)
    paper, paper_by_key = load_paper_reference()
    validate_cells(cells, paper_by_key)
    return {"registration": registration, "hash": hash_value, "cells": cells,
            "paper": paper, "paper_by_key": paper_by_key}


def load_paper_reference() -> tuple[list, dict]:
    require(PAPER_REFERENCE.is_file(), "published paper-validation-reference.json is missing")
    reference = read_json(PAPER_REFERENCE)
    require(isinstance(reference, list) and len(reference) == 8,
            "paper reference must contain eight speed/seed evaluations")
    by_key = {}
    for evaluation in reference:
        config = evaluation.get("config") or {}
        speed = int(config.get("ue_speed", -1))
        seed = int(config.get("seed", -1))
        require(speed in SPEEDS and seed in SEEDS, "paper reference speed/seed is invalid")
        require(evaluation.get("evaluation_phase") == "validation"
                and evaluation.get("evaluation_seeds") == list(SCENES)
                and int(evaluation.get("horizon", -1)) == 200
                and float(evaluation.get("objective_seconds", -1)) == 100.0,
                "paper reference is not a validation 200-step/100-second panel")
        by_key[speed, seed] = evaluation
    require(set(by_key) == {(speed, seed) for speed in SPEEDS for seed in SEEDS},
            "paper reference does not cover the full speed/seed grid")
    return reference, by_key


def scene_records(state: dict) -> list[dict]:
    records = []
    for switch in SWITCHES:
        for speed in SPEEDS:
            for actor in ACTORS:
                for seed in SEEDS:
                    evaluation = state["cells"][switch, speed, actor, seed]
                    for scene in evaluation["scenarios"]:
                        scenario = int(scene["scenario_seed"])
                        require(int(scene.get("decision_steps", -1)) == DECISION_STEPS,
                                f"v{speed} {actor} s{seed} scene{scenario}: decision_steps must be 200")
                        counts = scene.get("joint_action_counts") or {}
                        require(set(counts) == set(ACTION_NAMES),
                                f"v{speed} {actor} s{seed} scene{scenario}: expected nine action counts")
                        for name, value in counts.items():
                            require(isinstance(value, int) and not isinstance(value, bool),
                                    f"v{speed} {actor} s{seed} scene{scenario}: "
                                    f"action count {name} must be an integer, got {value!r}")
                            require(value >= 0,
                                    f"v{speed} {actor} s{seed} scene{scenario}: "
                                    f"action count {name} must be non-negative")
                        total = sum(counts.values())
                        require(total == ACTION_TOTAL,
                                f"v{speed} {actor} s{seed} scene{scenario}: action total must be "
                                f"{ACTION_TOTAL}, got {total}")
                        shares = {name: counts[name] / total for name in ACTION_NAMES}
                        require(abs(sum(shares.values()) - 1.0) < 1e-9,
                                "action shares must sum to one")
                        record = {
                            "switch": switch, "history_difference": switch,
                            "speed": speed, "train_seed": seed, "actor": actor,
                            "scenario": scenario, "digest": scene["initial_state_digest"],
                            "system_mbps": finite(scene["sum_rate_mbps"], "system rate"),
                        }
                        for name in ACTION_NAMES:
                            record[f"share_{name}"] = shares[name]
                        for field in DIAGNOSTICS:
                            require(field in scene, f"missing diagnostic {field}")
                            record[field] = finite(scene[field], field)
                        for field in OPTIONAL_DIAGNOSTICS:
                            value = scene.get(field, evaluation.get(field))
                            if value is not None:
                                record[field] = finite(value, field)
                        records.append(record)
    require(len(records) == 256, "expected 256 scene records")
    keys = {(r["switch"], r["speed"], r["train_seed"], r["actor"], r["scenario"]) for r in records}
    require(len(keys) == len(records), "duplicate scene record")
    return records


def panels(state: dict) -> dict:
    result = {}
    for switch in SWITCHES:
        for actor in ACTORS:
            result[switch, actor] = {
                (speed, seed): state["cells"][switch, speed, actor, seed]
                for speed in SPEEDS for seed in SEEDS}
    return result


def summarize(state: dict) -> tuple[dict, dict]:
    panels_by = panels(state)
    paper = state["paper_by_key"]
    contrasts = {
        "ordinary_tf_vs_ordinary_mlp": (panels_by[0, "transformer"], panels_by[0, "track_mlp"]),
        "difference_tf_vs_difference_mlp": (panels_by[1, "transformer"], panels_by[1, "track_mlp"]),
        "tf_switch_effect": (panels_by[1, "transformer"], panels_by[0, "transformer"]),
        "mlp_switch_effect": (panels_by[1, "track_mlp"], panels_by[0, "track_mlp"]),
        "ordinary_tf_vs_paper": (panels_by[0, "transformer"], paper),
        "difference_tf_vs_paper": (panels_by[1, "transformer"], paper),
        "ordinary_mlp_vs_paper": (panels_by[0, "track_mlp"], paper),
        "difference_mlp_vs_paper": (panels_by[1, "track_mlp"], paper),
    }
    summaries = {name: compute(treatment, reference)[0] for name, (treatment, reference) in contrasts.items()}
    interaction_rates = switch_interaction(state)
    interaction = bootstrap_summary(interaction_rates)
    return summaries, {"definition": "(difference TF - ordinary TF) - (difference MLP - ordinary MLP)",
                       "summary": interaction}


def rate_matrix(state: dict, switch: int, actor: str) -> np.ndarray:
    values = np.empty((len(SPEEDS), len(SEEDS), len(SCENES)), dtype=float)
    for i, speed in enumerate(SPEEDS):
        for j, seed in enumerate(SEEDS):
            evaluation = state["cells"][switch, speed, actor, seed]
            by_scene = {int(s["scenario_seed"]): float(s["sum_rate_mbps"])
                        for s in evaluation["scenarios"]}
            for k, scene in enumerate(SCENES):
                values[i, j, k] = by_scene[scene]
    return values


def switch_interaction(state: dict) -> np.ndarray:
    ordinary_tf = rate_matrix(state, 0, "transformer")
    difference_tf = rate_matrix(state, 1, "transformer")
    ordinary_mlp = rate_matrix(state, 0, "track_mlp")
    difference_mlp = rate_matrix(state, 1, "track_mlp")
    return (difference_tf - ordinary_tf) - (difference_mlp - ordinary_mlp)


def bootstrap_summary(values: np.ndarray, draws: int = 10000, seed: int = 811) -> dict:
    values = np.asarray(values, dtype=float)
    require(values.ndim == 3, "interaction must be speed/seed/scene")
    nseeds, nscenes = values.shape[1], values.shape[2]
    rng = np.random.default_rng(seed)
    it = rng.integers(nseeds, size=(draws, nseeds))
    isc = rng.integers(nscenes, size=(draws, nscenes))
    samples = values[:, it[:, :, None], isc[:, None, :]].mean(axis=(0, 2, 3))
    overall = float(values.mean())
    overall_ci = np.percentile(samples, [2.5, 97.5])
    speed_ci = []
    for index in range(len(SPEEDS)):
        samples_speed = values[index][it[:, :, None], isc[:, None, :]].mean(axis=(1, 2))
        speed_ci.append({"mean_mbps": float(values[index].mean()),
                         "ci95": [float(x) for x in np.percentile(samples_speed, [2.5, 97.5])]})
    return {"overall_mean_mbps": overall,
            "overall_ci95": [float(x) for x in overall_ci],
            "by_speed": {str(speed): speed_ci[i] for i, speed in enumerate(SPEEDS)}}


def diagnostics(records: list[dict]) -> dict:
    result = {}
    for switch in SWITCHES:
        result[str(switch)] = {}
        for actor in ACTORS:
            result[str(switch)][actor] = {}
            for speed in SPEEDS:
                rows = [r for r in records if r["switch"] == switch and r["actor"] == actor
                        and r["speed"] == speed]
                result[str(switch)][actor][str(speed)] = {
                    "scenes": len(rows),
                    "system_mbps_mean": float(np.mean([r["system_mbps"] for r in rows])),
                    "action_share_mean": {name: float(np.mean([r[f"share_{name}"] for r in rows]))
                                          for name in ACTION_NAMES},
                    "csi_age_p95_ms_mean": float(np.mean([r["csi_age_p95_ms"] for r in rows])),
                    "air_sum_rate_mbps_mean": float(np.mean([r["air_sum_rate_mbps"] for r in rows])),
                    "data_fronthaul_mbps_mean": float(np.mean([r["data_fronthaul_mbps"] for r in rows])),
                    "fronthaul_queue_delay_ms_mean": float(np.mean([r["fronthaul_queue_delay_ms"] for r in rows])),
                    "fronthaul_service_utilization_mean": float(np.mean([r["fronthaul_service_utilization"] for r in rows])),
                }
                for optional in OPTIONAL_DIAGNOSTICS:
                    values = [r[optional] for r in rows if optional in r]
                    if values:
                        result[str(switch)][actor][str(speed)][f"{optional}_mean"] = float(np.mean(values))
    return result


def write_outputs(out: Path, state: dict, records: list[dict], summaries: dict,
                  interaction: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    extra_fields = [field for field in OPTIONAL_DIAGNOSTICS
                    if any(field in record for record in records)]
    fields = ["switch", "history_difference", "speed", "train_seed", "actor", "scenario",
              "digest", "system_mbps"] + [f"share_{name}" for name in ACTION_NAMES] + \
             list(DIAGNOSTICS) + extra_fields
    with (out / "scene.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key, "") for key in fields})
    payload = {
        "run": str(state["run"]),
        "run_hash": state["hash"],
        "registration": state["registration"],
        "contrasts": summaries,
        "switch_interaction": interaction,
        "diagnostics": diagnostics(records),
        "verification": {
            "cells": 32, "scenes": len(records), "seeds": list(SEEDS),
            "speeds": list(SPEEDS), "steps": STEPS, "horizon": 200,
            "objective_seconds": 100,
        },
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf8")
    lines = [
        "# History-difference 开发结果导出", "",
        f"run：`{state['run']}`（hash `{state['hash']}`）。"
        f"完整 **32 个 evaluation cell**：2 个开关 × 2 个 actor × 4 速度 × 2 种子；"
        "每 cell 8 个配对验证场景，200 步/100 秒，注册预算 9600 步。"
        "`dev_0` 为普通条件，`dev_1` 为历史差分条件。", "",
        "## 校验", "",
        "- 全部 cell 为 validation，场景顺序与 digest 一致，动作计数为九类且份额和为 1；"
        "CSI 年龄与前传诊断逐场导出。",
        "- 论文相对结果使用已发布 `paper-validation-reference.json` 的逐场 validation 参考。",
        "- 区间按训练种子×场景配对重抽样（10000 次），步不作为独立重复。", "",
        "## 主要配对差（正值为 treatment 更高；完整数值见 summary.json）", "",
        "| 对照 | 0 m/s | 5 m/s | 15 m/s | 30 m/s | 相邻差（0→5/5→15/15→30） | 斜率 |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for name, label in (
        ("ordinary_tf_vs_ordinary_mlp", "普通 TF − 普通 MLP"),
        ("difference_tf_vs_difference_mlp", "差分 TF − 差分 MLP"),
        ("tf_switch_effect", "TF 开关效应（差分−普通）"),
        ("mlp_switch_effect", "MLP 开关效应（差分−普通）"),
        ("ordinary_tf_vs_paper", "普通 TF − paper"),
        ("difference_tf_vs_paper", "差分 TF − paper"),
    ):
        summary = summaries[name]
        values = []
        for index in range(len(SPEEDS)):
            ci = summary["gain_ci95"][index]
            values.append(f"{summary['gain_mbps'][index]:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
        adjacent = " / ".join(f"{value:+.2f}" for value in summary["adjacent_mbps"])
        lines.append(f"| {label} | " + " | ".join(values) + f" | {adjacent} | "
                     f"{summary['slope']:+.2f} [{summary['slope_ci95'][0]:+.2f}, "
                     f"{summary['slope_ci95'][1]:+.2f}] |")
    lines.extend([
        "", "## 开关×架构交互", "",
        "定义：`(差分 TF − 普通 TF) − (差分 MLP − 普通 MLP)`。", "",
        "| 速度 | 交互 Mbps | 95% CI |", "|---:|---:|---|",
    ])
    for speed in SPEEDS:
        item = interaction["summary"]["by_speed"][str(speed)]
        lines.append(f"| {speed} | {item['mean_mbps']:+.2f} | "
                     f"[{item['ci95'][0]:+.2f}, {item['ci95'][1]:+.2f}] |")
    lines.extend([
        "", "## 动作份额与诊断", "",
        "九个动作份额、system Mbps、CSI 年龄、air/data fronthaul、队列/丢弃/服务利用率逐场在 `scene.csv`；"
        "分开关/actor/速度的均值在 `summary.json` 的 `diagnostics`。", "",
        r"复现命令：`.\.venv\Scripts\python.exe .\scripts\export_history_difference.py --run <run> --out <out>`", "",
    ])
    (out / "report.md").write_text("\n".join(lines), encoding="utf8")


def export_run(run: Path, out: Path) -> dict:
    run = run.resolve()
    require(run.is_dir(), f"run directory not found: {run}")
    state = validate_and_load(run)
    state["run"] = run
    records = scene_records(state)
    summaries, interaction = summarize(state)
    write_outputs(out.resolve(), state, records, summaries, interaction)
    return {"records": len(records), "contrasts": len(summaries)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = export_run(args.run, args.out)
        print(f"exported {result['records']} scenes and {result['contrasts']} contrasts")
        return 0
    except ExportError as error:
        print(f"[history-difference] ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
