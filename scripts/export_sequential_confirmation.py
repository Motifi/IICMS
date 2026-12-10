#!/usr/bin/env python
"""Render the frozen independent sequential-decoder confirmation panel.

Inputs (written by the running confirmation jobs after all cells are complete):

    <run>/freeze.json
    <run>/summary.json
    <run>/baselines.json
    <run>/decoded/v{speed}/{actor}_s{seed}.json

The three learned actors are ``original`` (paper MAPPO), ``track_mlp`` and
``transformer``.  Baselines are the existing strong planner and calibrated fixed
action panels under ``baselines["planner"]`` and ``baselines["fixed"]``.

This exporter validates the entire 5-seed x 20-scene x 4-speed x 3-actor panel,
recomputes the six registered contrasts with ``report_paper_pairs.compute``,
and requires the recomputed summary to equal the existing summary within a
floating-point tolerance.  It writes only after every validation succeeds:

    report.md, summary.json, scenarios.csv, diagnostics-by-speed.csv, learning-curves.csv,
    sum-rate-vs-speed.{pdf,png}, training-curves.{pdf,png}, paired-gains.{pdf,png}

The frozen ``freeze.json`` is read-only and is never written or replaced.

Run from the repository root after the background evaluation is complete:

    .\.venv\Scripts\python.exe .\scripts\export_sequential_confirmation.py \
        --run analysis_outputs/paper_mobile/sequential_confirmation_107500 \
        --out reports/paper-mobile/sequential-confirmation
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from scripts.report_paper_pairs import compute  # noqa: E402

SPEEDS = (0, 5, 15, 30)
SEEDS = (593, 661, 743, 829, 947)
SCENES = tuple(range(107500, 107520))
LEARNED = ("original", "track_mlp", "transformer")
BASELINES = ("planner", "fixed")
STEPS = 9600
HORIZON = 200
OBJECTIVE_SECONDS = 100.0
DECISIONS = 30 * 200
ACTION_NAMES = ("JT_L2", "JT_L3", "JT_L4", "JT_L5", "CB_L2", "CB_L3", "CB_L4",
                "CB_L5", "NC")
CONTRASTS = (
    ("transformer_minus_original", "transformer", "original"),
    ("transformer_minus_track_mlp", "transformer", "track_mlp"),
    ("transformer_minus_planner", "transformer", "planner"),
    ("track_mlp_minus_planner", "track_mlp", "planner"),
    ("transformer_minus_fixed", "transformer", "fixed"),
    ("track_mlp_minus_fixed", "track_mlp", "fixed"),
)
LABELS = {
    "transformer": "AP-track Transformer",
    "track_mlp": "matched MLP",
    "original": "paper MAPPO",
    "planner": "strong causal planner",
    "fixed": "calibrated fixed action",
}
SCENARIO_FIELDS = (
    "method", "policy_kind", "speed", "training_seed", "scenario", "digest",
    "sum_rate_mbps", "mode_JT", "mode_CB", "mode_NC", "air_sum_rate_mbps",
    "data_fronthaul_mbps", "csi_age_p95_ms", "fronthaul_service_utilization",
    "nonanchor_decisions", "decision_steps", "mean_decision_s", "p95_decision_s",
    "within_500ms", *ACTION_NAMES,
)
CURVE_FIELDS = ("actor", "speed", "training_seed", "environment_steps", "sum_rate_mbps",
                "rollout_seconds", "update_seconds")


class ExportError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ExportError(message)


def read_json(path: Path):
    require(path.is_file(), f"missing input: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def finite(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ExportError(f"{label}: invalid number {value!r}") from error
    require(math.isfinite(number), f"{label}: number must be finite")
    return number


def validate_actions(counts, label: str) -> dict:
    require(isinstance(counts, dict) and set(counts) == set(ACTION_NAMES),
            f"{label}: expected nine action counts")
    result = {}
    for name in ACTION_NAMES:
        value = counts[name]
        require(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
                f"{label}: action {name} must be a non-negative integer")
        result[name] = int(value)
    require(sum(result.values()) == DECISIONS,
            f"{label}: action counts must sum to {DECISIONS}")
    return result


def mode_shares(counts: dict) -> tuple[float, float, float]:
    total = sum(counts.values())
    require(total == DECISIONS, "mode shares require 6000 decisions")
    jt = sum(counts[name] for name in ACTION_NAMES if name.startswith("JT_"))
    cb = sum(counts[name] for name in ACTION_NAMES if name.startswith("CB_"))
    return jt / total, cb / total, counts["NC"] / total


def validate_cell(cell: dict, speed: int, seed: int | None, actor: str | None,
                  expected_phase: str, label: str) -> None:
    config = cell.get("config") or {}
    require(cell.get("evaluation_phase") == expected_phase,
            f"{label}: phase must be {expected_phase}")
    require(cell.get("evaluation_seeds") == list(SCENES),
            f"{label}: evaluation seeds must be 107500-107519")
    require(int(cell.get("horizon", -1)) == HORIZON
            and float(cell.get("objective_seconds", -1)) == OBJECTIVE_SECONDS,
            f"{label}: expected 200 steps / 100 seconds")
    require(int(config.get("num_env_steps", -1)) == STEPS,
            f"{label}: num_env_steps must be 9600")
    require(int(config.get("ue_speed", -1)) == speed,
            f"{label}: speed differs from path")
    if seed is not None:
        require(int(config.get("seed", -1)) == seed, f"{label}: training seed differs")
    if actor is not None:
        require(config.get("paper_actor") == actor, f"{label}: actor differs")
    scenarios = cell.get("scenarios") or []
    require(len(scenarios) == len(SCENES), f"{label}: expected twenty scenes")
    require([int(scene["scenario_seed"]) for scene in scenarios] == list(SCENES),
            f"{label}: scenario order differs")
    for scene in scenarios:
        sid = int(scene["scenario_seed"])
        require(len(scene.get("initial_state_digest", "")) == 64,
                f"{label} scene{sid}: malformed digest")
        finite(scene.get("sum_rate_mbps"), f"{label} scene{sid}: rate")
        if actor is not None:
            require(int(scene.get("decision_steps", -1)) == HORIZON,
                    f"{label} scene{sid}: decision_steps must be 200")
            validate_actions(scene.get("joint_action_counts"), f"{label} scene{sid}")
    require(abs(float(cell["sum_rate_mbps"])
                - float(np.mean([float(s["sum_rate_mbps"]) for s in scenarios]))) <= 1e-8,
            f"{label}: sum_rate_mbps is not the scene mean")


def load_learned(run: Path, phase: str) -> dict:
    cells = {}
    for actor in LEARNED:
        for speed in SPEEDS:
            for seed in SEEDS:
                path = run / "decoded" / f"v{speed}" / f"{actor}_s{seed}.json"
                require(path.is_file(), f"missing decoded cell: {path}")
                cell = read_json(path)
                validate_cell(cell, speed, seed, actor, phase, f"{actor} v{speed} s{seed}")
                cells[actor, speed, seed] = cell
    require(len(cells) == len(LEARNED) * len(SPEEDS) * len(SEEDS),
            "expected 60 learned cells")
    return cells


def load_baselines(run: Path, phase: str) -> tuple[dict, dict]:
    payload = read_json(run / "baselines.json")
    require(payload.get("complete") is True, "baseline evaluation incomplete")
    require(payload.get("freeze") == read_json(run / "freeze.json"), "baseline freeze differs")
    panels = {}
    records = {}
    for name in BASELINES:
        require(isinstance(payload.get(name), dict), f"baselines.json lacks {name}")
        require(set(payload[name]) == {str(speed) for speed in SPEEDS},
                f"baselines.json {name} must map all four speed strings")
        panels[name] = {}
        for speed in SPEEDS:
            cell = payload[name][str(speed)]
            validate_cell(cell, speed, None, None, phase, f"{name} v{speed}")
            describe = cell.get("scenarios") or []
            require(len(describe) == len(SCENES), f"{name} v{speed}: expected twenty scenes")
            panels[name][speed] = cell
        require(isinstance(payload.get("records", {}).get(name), dict),
                f"baselines.json lacks per-scene {name} records")
        entries = payload["records"][name]
        require(len(entries) == len(SPEEDS) * len(SCENES),
                f"baselines.json {name} records must be 4x20")
        rows = {}
        for key, record in entries.items():
            require(isinstance(record, dict), f"{name} record {key}: not an object")
            speed = int(record["speed"])
            scene = int(record.get("scenario", record.get("scene", -1)))
            require(speed in SPEEDS and scene in SCENES, f"{name} record {key}: outside grid")
            counts = validate_actions(record.get("action_counts"), f"{name} record {key}")
            digest = record.get("digest")
            require(len(digest or "") == 64, f"{name} record {key}: malformed digest")
            source = next((s for s in panels[name][speed]["scenarios"]
                           if int(s["scenario_seed"]) == scene), None)
            require(source is not None, f"{name} record {key}: scene missing from panel")
            require(counts == source.get("joint_action_counts"), f"{name} record {key}: panel actions differ")
            require(source["initial_state_digest"] == digest,
                    f"{name} record {key}: digest differs from panel")
            rate = finite(record.get("planner_mbps" if name == "planner" else "fixed_mbps"),
                          f"{name} record {key}: rate")
            require(abs(rate - float(source["sum_rate_mbps"])) <= 1e-8,
                    f"{name} record {key}: panel rate differs from record")
            if name == "planner":
                finite(record.get("mean_decision_s"), f"{name} record {key}: mean latency")
                finite(record.get("p95_decision_s"), f"{name} record {key}: p95 latency")
                on_time = record.get("within_500ms")
                require(type(on_time) is int and 0 <= on_time <= HORIZON, f"{name} record {key}: invalid timing count")
            rows[(speed, scene)] = record | {"_counts": counts}
        require(set(rows) == {(speed, scene) for speed in SPEEDS for scene in SCENES},
                f"{name} records incomplete")
        records[name] = rows
    return panels, records


def validate_digests(learned: dict, baseline_panels: dict) -> None:
    for speed in SPEEDS:
        for scene in SCENES:
            digests = set()
            for actor in LEARNED:
                for seed in SEEDS:
                    cell = learned[actor, speed, seed]
                    source = next(s for s in cell["scenarios"]
                                  if int(s["scenario_seed"]) == scene)
                    digests.add(source["initial_state_digest"])
            for name in BASELINES:
                source = next(s for s in baseline_panels[name][speed]["scenarios"]
                              if int(s["scenario_seed"]) == scene)
                digests.add(source["initial_state_digest"])
            require(len(digests) == 1,
                    f"digest disagreement at speed {speed} scene {scene}")


def summary_panels(learned: dict, baseline_panels: dict) -> dict:
    result = {}
    for actor in LEARNED:
        result[actor] = {(speed, seed): learned[actor, speed, seed]
                         for speed in SPEEDS for seed in SEEDS}
    for name in BASELINES:
        result[name] = {(speed, seed): baseline_panels[name][speed]
                        for speed in SPEEDS for seed in SEEDS}
    return result


def recompute(learned: dict, baseline_panels: dict) -> dict:
    panels = summary_panels(learned, baseline_panels)
    result = {}
    for name, treatment, reference in CONTRASTS:
        summary, rows = compute(panels[treatment], panels[reference])
        result[name] = summary | {"paired_scenes": rows}
    return result


def close_value(left, right, path: str) -> None:
    if isinstance(left, float) or isinstance(right, float):
        require(isinstance(left, (int, float)) and not isinstance(left, bool)
                and isinstance(right, (int, float)) and not isinstance(right, bool),
                f"summary field {path}: expected numeric values")
        scale = max(1.0, abs(float(left)), abs(float(right)))
        require(abs(float(left) - float(right)) <= 1e-8 * scale,
                f"summary field {path}: {left!r} != {right!r}")
        return
    if isinstance(left, dict):
        require(isinstance(right, dict) and set(left) == set(right),
                f"summary field {path}: object keys differ")
        for key in left:
            close_value(left[key], right[key], f"{path}.{key}")
        return
    if isinstance(left, (list, tuple)):
        require(isinstance(right, (list, tuple)) and len(left) == len(right),
                f"summary field {path}: list length differs")
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            close_value(a, b, f"{path}[{index}]")
        return
    require(left == right, f"summary field {path}: {left!r} != {right!r}")


def validate_summary(existing: dict, recomputed: dict) -> None:
    require(set(existing) == set(recomputed), "summary.json contrast names differ")
    for name in recomputed:
        close_value(existing[name], recomputed[name], name)


def summary_rates(summaries: dict) -> dict:
    rates = {}

    def put(method: str, values: list) -> None:
        if method in rates:
            require(all(abs(a - b) <= 1e-8 for a, b in zip(rates[method], values, strict=True)),
                    f"inconsistent absolute rate for {method}")
        else:
            rates[method] = [float(v) for v in values]

    for name, treatment, reference in CONTRASTS:
        summary = summaries[name]
        put(treatment, summary["treatment_mbps"])
        put(reference, summary["reference_mbps"])
    require(set(rates) == set(LEARNED) | set(BASELINES), "missing method rates")
    return rates


def load_curves(learned: dict, freeze: dict) -> list[dict]:
    rows = []
    expected_steps = list(range(400, STEPS + 1, 400))
    for actor in LEARNED:
        for speed in SPEEDS:
            trajectories = []
            for seed in SEEDS:
                cell = learned[actor, speed, seed]
                run_dir = Path(cell.get("run_dir", ""))
                path = run_dir / "logs" / "curve.csv"
                require(path.is_file(), f"missing training curve: {path}")
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream)
                    curve = list(reader)
                require(reader.fieldnames is not None
                        and "environment_steps" in reader.fieldnames
                        and "sum_rate_mbps" in reader.fieldnames,
                        f"training curve {path}: unexpected fields")
                steps = [int(item["environment_steps"]) for item in curve]
                require(steps == expected_steps,
                        f"training curve {path}: expected step grid through {STEPS}")
                values = [finite(item["sum_rate_mbps"], f"curve {path} step {step}")
                          for item, step in zip(curve, steps, strict=True)]
                trajectories.append(values)
                for step, value, interval in zip(steps, values, curve, strict=True):
                    rows.append({"actor": actor, "speed": speed, "training_seed": seed,
                                 "environment_steps": step, "sum_rate_mbps": value,
                                 "rollout_seconds": finite(interval["rollout_seconds"], "rollout time"),
                                 "update_seconds": finite(interval["update_seconds"], "update time")})
            require(len(trajectories) == len(SEEDS), "training curve seed count differs")
    require(len(rows) == len(LEARNED) * len(SPEEDS) * len(SEEDS) * len(expected_steps),
            "training curve row count differs")
    return rows


def learned_scenario_rows(learned: dict) -> list[dict]:
    rows = []
    for actor in LEARNED:
        for speed in SPEEDS:
            for seed in SEEDS:
                for scene in learned[actor, speed, seed]["scenarios"]:
                    counts = validate_actions(scene.get("joint_action_counts"),
                                              f"{actor} v{speed} s{seed} scene{scene['scenario_seed']}")
                    jt, cb, nc = mode_shares(counts)
                    rows.append({
                        "method": actor, "policy_kind": "learned", "speed": speed,
                        "training_seed": seed, "scenario": int(scene["scenario_seed"]),
                        "digest": scene["initial_state_digest"],
                        "sum_rate_mbps": finite(scene["sum_rate_mbps"], "learned rate"),
                        "mode_JT": jt, "mode_CB": cb, "mode_NC": nc,
                        "air_sum_rate_mbps": optional(scene, "air_sum_rate_mbps"),
                        "data_fronthaul_mbps": optional(scene, "data_fronthaul_mbps"),
                        "csi_age_p95_ms": optional(scene, "csi_age_p95_ms"),
                        "fronthaul_service_utilization": optional(scene, "fronthaul_service_utilization"),
                        "nonanchor_decisions": optional_int(scene, "nonanchor_decisions"),
                        "decision_steps": HORIZON,
                        "mean_decision_s": "", "p95_decision_s": "", "within_500ms": "",
                        **counts,
                    })
    return rows


def optional(scene: dict, key: str):
    value = scene.get(key)
    return "" if value is None else finite(value, key)


def optional_int(scene: dict, key: str):
    value = scene.get(key)
    return "" if value is None else int(value)


def baseline_scenario_rows(records: dict) -> list[dict]:
    rows = []
    for name in BASELINES:
        for (speed, scene), record in sorted(records[name].items()):
            jt, cb, nc = mode_shares(record["_counts"])
            row = {
                "method": name, "policy_kind": "baseline", "speed": speed,
                "training_seed": "", "scenario": scene, "digest": record["digest"],
                "sum_rate_mbps": finite(record.get("planner_mbps" if name == "planner"
                                                  else "fixed_mbps"), "baseline rate"),
                "mode_JT": jt, "mode_CB": cb, "mode_NC": nc,
                "air_sum_rate_mbps": "", "data_fronthaul_mbps": "",
                "csi_age_p95_ms": "", "fronthaul_service_utilization": "",
                "nonanchor_decisions": "", "decision_steps": HORIZON,
                "mean_decision_s": record["mean_decision_s"] if name == "planner" else "",
                "p95_decision_s": record["p95_decision_s"] if name == "planner" else "",
                "within_500ms": int(record["within_500ms"]) if name == "planner" else "",
                **record["_counts"],
            }
            rows.append(row)
    return rows


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def diagnostic_summary(rows: list[dict], anchors: dict) -> list[dict]:
    summaries = []
    for method in (*LEARNED, *BASELINES):
        for speed in SPEEDS:
            cells = [row for row in rows if row["method"] == method and row["speed"] == speed]
            expected = len(SCENES) * (len(SEEDS) if method in LEARNED else 1)
            require(len(cells) == expected, f"diagnostic panel incomplete: {method} at {speed}")
            counts = {action: sum(row[action] for row in cells) for action in ACTION_NAMES}
            total = sum(counts.values())
            require(total == DECISIONS * expected, "wrong diagnostic decision count")
            shares = {action: n / total for action, n in counts.items()}
            summary = dict(method=method, speed_mps=speed, trajectories=expected, ue_decisions=total)
            anchor=anchors[str(speed)]
            changed=total-counts[anchor]
            if method in ("transformer","track_mlp"):
                require(changed == sum(r["nonanchor_decisions"] for r in cells),
                        f"{method} action counts disagree with departures from {anchor}")
            summary.update(fixed_anchor=anchor, off_anchor_fraction=changed/total)
            summary.update({f"mode_{m}": sum(v for k, v in shares.items() if k.startswith(m))
                            for m in ("NC", "CB", "JT")})
            summary.update({f"share_{action}": shares[action] for action in ACTION_NAMES})
            for field in ("sum_rate_mbps", "air_sum_rate_mbps", "data_fronthaul_mbps",
                          "fronthaul_service_utilization", "csi_age_p95_ms"):
                values = [row[field] for row in cells if row[field] != ""]
                require(len(values) in (0, expected), f"partially missing {method} diagnostic {field}")
                summary[field] = float(np.mean(values)) if values else ""
            summaries.append(summary)
    return summaries


def write_paired_gains(out: Path, summaries: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, reference in zip(axes, ("original", "track_mlp"), strict=True):
        values = summaries[f"transformer_minus_{reference}"]
        lower, upper = np.asarray(values["gain_ci95"]).T
        ax.vlines(SPEEDS, lower, upper, linewidth=2)
        ax.plot(SPEEDS, values["gain_mbps"], "o-")
        ax.axhline(0, color="grey", linestyle=":", linewidth=1)
        ax.set(xticks=SPEEDS, xlabel="UE speed (m/s)", ylabel="Gain (Mbps)",
               title=f"Transformer minus {LABELS[reference]}")
    fig.suptitle("Mean gain and paired 95% intervals")
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"paired-gains.{suffix}", dpi=180)
    plt.close(fig)


def write_figures(out: Path, rates: dict, curves: list[dict], summaries: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.2), layout="constrained")
    for method in ("transformer", "track_mlp", "original", "planner", "fixed"):
        ax.plot(SPEEDS, rates[method], marker="o", label=LABELS[method])
    ax.set(xlabel="UE speed (m/s)", ylabel="Delivered system sum rate (Mbps)",
           title="Independent 107500 panel: 100-second delivered Sum Rate")
    ax.set_xticks(SPEEDS)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(out / "sum-rate-vs-speed.png", dpi=180)
    fig.savefig(out / "sum-rate-vs-speed.pdf")
    plt.close(fig)

    write_paired_gains(out, summaries)

    by = {}
    for row in curves:
        by.setdefault((row["speed"], row["actor"]), []).append(row)
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.0), layout="constrained")
    for speed, ax in zip(SPEEDS, axes.flat, strict=True):
        for actor in LEARNED:
            grouped = by[speed, actor]
            steps = sorted({int(row["environment_steps"]) for row in grouped})
            matrix = np.array([[next(row["sum_rate_mbps"] for row in grouped
                                     if row["training_seed"] == seed
                                     and int(row["environment_steps"]) == step)
                                for step in steps] for seed in SEEDS])
            line, = ax.plot(steps, matrix.mean(axis=0), label=LABELS[actor])
            ax.fill_between(steps, matrix.min(axis=0), matrix.max(axis=0),
                            color=line.get_color(), alpha=0.10)
        ax.set(title=f"{speed} m/s", xlabel="Training environment steps",
               ylabel="Rollout sum rate (Mbps)")
        ax.grid(alpha=0.2)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Training mean and range across five independent seeds")
    fig.savefig(out / "training-curves.png", dpi=180)
    fig.savefig(out / "training-curves.pdf")
    plt.close(fig)


def report_text(summaries: dict, rates: dict, records: dict, freeze: dict) -> str:
    lines = [
        "# 初始顺序解码 MAPPO 独立确认", "",
        f"独立面板：场景 **107500–107519**，训练种子 **{list(SEEDS)}**，四档速度 0/5/15/30 m/s；"
        "三种学习策略各训练 5 个种子 × 4 档速度，共 60 个模型。每个模型评估 20 个场景。"
        "每条轨迹连续 200 步、100 秒，主指标为实际交付、JT 去重后的系统 Sum Rate。"
        "代码、超参数与训练预算在开启此测试面板前冻结。", "",
        "## 四档速度绝对速率（Mbps）", "",
        "| 方法 | 0 m/s | 5 m/s | 15 m/s | 30 m/s |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in ("transformer", "track_mlp", "original", "planner", "fixed"):
        lines.append(f"| {LABELS[method]} | " + " | ".join(f"{v:.2f}" for v in rates[method]) + " |")
    matched = summaries["transformer_minus_track_mlp"]
    slope_lo, slope_hi = matched["slope_ci95"]
    trend = ("整体增益随速度上升" if slope_lo > 0 else
             "整体增益随速度下降" if slope_hi < 0 else "整体斜率区间覆盖零，方向仍不确定")
    static_contrasts = ("transformer_minus_track_mlp", "track_mlp_minus_planner", "track_mlp_minus_fixed")
    static_supported = all(summaries[name]["gain_ci95"][0][0] > 0 for name in static_contrasts)
    paper_support = [str(speed) for speed, interval in
                     zip(SPEEDS, summaries["transformer_minus_original"]["gain_ci95"], strict=True)
                     if interval[0] > 0]
    lines.extend(["", "## 假设检验", "",
                  f"Transformer 相对论文版 MAPPO 的逐档配对区间下界大于零的速度为 "
                  f"{', '.join(paper_support) + ' m/s' if paper_support else '无'}。",
                  "这组差异包含训练目标、参数共享和解码规则的合计影响。匹配 MLP 与 Transformer "
                  "共享训练预算、奖励、输入历史和解码规则，二者之差用于评估 Actor 架构贡献。",
                  "在 0 m/s 下，Transformer 高于匹配 MLP 且 MLP 高于固定和因果搜索基线的排序"
                  f"{'得到三项逐项配对区间支持' if static_supported else '未获三项逐项配对区间完整支持'}。",
                  f"以匹配 MLP 为参照，{trend}。三个相邻速度差中，"
                  f"{sum(low > 0 for low, high in matched['adjacent_familywise_ci95'])} 个同时区间完全高于零。"])
    lines.extend([
        "", "## 主对照：绝对差、相对差与配对 95% 区间", "",
        "| 对照 | 速度 | Δ Mbps [95% CI] | 相对差 % [95% CI] |",
        "|---|---:|---|---|",
    ])
    for name, treatment, reference in CONTRASTS:
        summary = summaries[name]
        for index, speed in enumerate(SPEEDS):
            lo, hi = summary["gain_ci95"][index]
            rlo, rhi = summary["gain_percent_ci95"][index]
            lines.append(
                f"| {LABELS[treatment]} − {LABELS[reference]} | {speed} | "
                f"{summary['gain_mbps'][index]:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                f"{summary['gain_percent'][index]:+.2f}% [{rlo:+.2f}, {rhi:+.2f}] |")
    lines.extend([
        "", "## 整体趋势、相邻同时区间与非正场景", "",
        "| 对照 | 斜率 [95% CI] | 0→5 同时区间 | 5→15 同时区间 | 15→30 同时区间 | 四档合计持平或负增益/总配对 |",
        "|---|---|---|---|---|---:|",
    ])
    for name, treatment, reference in CONTRASTS:
        summary = summaries[name]
        adjacent = summary["adjacent_familywise_ci95"]
        nonpositive = sum(row["gain"] <= 1e-8 for row in summary["paired_scenes"])
        lines.append(
            f"| {LABELS[treatment]} − {LABELS[reference]} | "
            f"{summary['slope']:+.2f} [{summary['slope_ci95'][0]:+.2f}, {summary['slope_ci95'][1]:+.2f}] | "
            f"{summary['adjacent_mbps'][0]:+.2f} [{adjacent[0][0]:+.2f}, {adjacent[0][1]:+.2f}] | "
            f"{summary['adjacent_mbps'][1]:+.2f} [{adjacent[1][0]:+.2f}, {adjacent[1][1]:+.2f}] | "
            f"{summary['adjacent_mbps'][2]:+.2f} [{adjacent[2][0]:+.2f}, {adjacent[2][1]:+.2f}] | "
            f"{nonpositive}/{len(summary['paired_scenes'])} |")
    static = sorted(rates, key=lambda method: -rates[method][0])
    lines.extend(["", "## Transformer 与匹配 MLP 的逐轨迹结果", "",
                  "每档 5 个训练种子 × 20 个场景。逐对差值在 ±1e−8 Mbps 内计为持平。",
                  "", "| 速度 (m/s) | 胜 | 平 | 负 | 最小差值 (Mbps) | 对应训练种子 / 场景 |",
                  "|---:|---:|---:|---:|---:|---|"])
    for speed in SPEEDS:
        paired = [row for row in matched["paired_scenes"] if row["speed"] == speed]
        worst = min(paired, key=lambda row: row["gain"])
        wins = sum(row["gain"] > 1e-8 for row in paired)
        losses = sum(row["gain"] < -1e-8 for row in paired)
        lines.append(f"| {speed} | {wins} | {len(paired)-wins-losses} | {losses} | "
                     f"{worst['gain']:+.2f} | {worst['train_seed']} / {worst['scenario']} |")
    order_text = LABELS[static[0]]
    for a, b in zip(static, static[1:]):
        order_text += (" = " if abs(rates[a][0] - rates[b][0]) < 1e-9 else " > ") + LABELS[b]
    lines.extend([
        "", "## 静止时的均值排序", "",
        f"0 m/s 的实测均值排序为 **{order_text}**。上表给出六组预登记对照的配对区间。", "",
        "## 训练数据额外成本与测时限制", "",
        f"单列训练数据额外成本：`{freeze.get('shared_teacher_cost', '未登记')}`；"
        f"教师训练场景 `{freeze.get('teacher_training_scenes', '未登记')}`。"
        "Transformer 和匹配 MLP 共用冻结的顺序解码规则和 ridge 分数。论文版 MAPPO 按原策略执行。", "",
        "因果搜索基线从已到达的集中式报告生成 8 对信道样本，每个决策步对 30 个 UE "
        "和九个合法动作做一轮坐标搜索，共评分 271 个联合配置。固定策略按速度依次为 CB-L5、CB-L5、CB-L5、NC。"
        "所有方法共用论文口径的快层与逐 AP 前传结算。", "",
        f"planner 的逐场 wall-clock 均值/P95 延迟在 `scenarios.csv` 中归档；"
        f"共 {len(records['planner'])} 条轨迹，其中 "
        f"{sum(int(r['within_500ms']) < HORIZON for r in records['planner'].values())} 条至少一次超时。"
        f"超过 500 ms 的决策合计 {sum(HORIZON-int(r['within_500ms']) for r in records['planner'].values())}"
        f"/{HORIZON*len(records['planner'])} 次，吞吐按这些决策实际执行的结果计算。"
        "固定策略的决策延迟未单独计时，该列留空。", "",
        "本次独立测试覆盖五个训练种子、二十个场景和四个离散速度。"
        "两个学习策略间的区间按训练种子和场景配对重抽样。固定策略与搜索策略各在每档每场执行一次，"
        "与它们比较时只对学习策略重抽训练种子，同一场景复用同一份基线结果。延迟在本机测量。", "",
        "## 生成文件", "",
        "- `summary.json`：六对主对照的复算结果，逐字段核对，数值容差为 1e-8 × max(1, 两值的绝对值)",
        "- `scenarios.csv`：逐场模式占比、CSI 年龄、前传诊断和基线延迟；基线缺失字段留空",
        "- `learning-curves.csv`、`training-curves.pdf/png`：5 个训练种子的训练曲线，CSV 同时保存每 400 环境步的采样和更新实测秒数。选模使用预登记的最后一步。",
        "- `sum-rate-vs-speed.pdf/png`：四档速度的 100 秒平均 Sum Rate",
        "- `paired-gains.pdf/png`：Transformer 相对两种 MAPPO 对照的增益与配对 95% 区间",
        "- `scenarios.csv` 的九个动作列记录每场 6000 次 UE 决策的模式和对应簇规模计数。", "",
        "[按方法和速度汇总的诊断](diagnostics-by-speed.csv)给出三种模式与九个联合动作占全部 UE 决策的比例。"
        "前传负载和 CSI 年龄按等长轨迹取平均。顺序解码器的 CSI 列先对每步的 P95 取时间平均，"
        "论文版 MAPPO 则先在每条轨迹内汇集年龄样本计算 P95。", "",
        "## 在仓库根目录复现", "",
        f"冻结的源码见 [source.zip](source.zip)，其中 {len(freeze['sources'])} 个文件逐项对应 [freeze.json](freeze.json) 的 SHA-256。"
        "复现时保留归档的原始换行。训练教师数据与已拟合的 ridge 参数分别来自 "
        "[开发集教师数据](https://github.com/Motifi/IICMS/blob/a6efa0f/reports/paper-mobile/development/causal-teacher-data.zip) 和"
        "[解码器归档](https://github.com/Motifi/IICMS/blob/a6efa0f/reports/paper-mobile/development/sequential-credit/policies.zip)。", "",
        "```powershell",
        "python scripts/confirm_sequential_decoder.py freeze",
        "python scripts/confirm_sequential_decoder.py evaluate --jobs 3",
        "python scripts/confirm_sequential_baselines.py --run analysis_outputs/paper_mobile/sequential_confirmation_107500",
        "python scripts/confirm_sequential_decoder.py report",
        "python scripts/export_sequential_confirmation.py --run analysis_outputs/paper_mobile/sequential_confirmation_107500 --out reports/paper-mobile/sequential-confirmation",
        "```", "",
    ])
    return "\n".join(lines)


def export(run: Path, out: Path) -> None:
    run = run.resolve()
    out = out.resolve()
    require(out != run, "--out must not be the input run directory")
    freeze = read_json(run / "freeze.json")
    source_dir = ROOT / "reports/paper-mobile/sequential-confirmation"
    require(read_json(source_dir / "freeze.json") == freeze, "input differs from registered freeze")
    source_zip = source_dir / "source.zip"
    with zipfile.ZipFile(source_zip) as archive:
        require(sorted(archive.namelist()) == sorted(freeze["sources"]), "archive member list differs")
        for name, expected in freeze["sources"].items():
            require(hashlib.sha256(archive.read(name)).hexdigest() == expected, f"archive differs: {name}")
            require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, f"source differs: {name}")
    for artifact in ("freeze.json", "source.zip"):
        dest = out / artifact
        if dest.exists() and dest.resolve() != (source_dir/artifact).resolve():
            require(dest.read_bytes() == (source_dir/artifact).read_bytes(), f"output has different {artifact}")
    require(list(freeze.get("scenarios", ())) == list(SCENES), "freeze scenarios differ")
    require(list(freeze.get("seeds", ())) == list(SEEDS), "freeze seeds differ")
    require(list(freeze.get("speeds", ())) == list(SPEEDS), "freeze speeds differ")
    require(int(freeze.get("steps", -1)) == STEPS, "freeze steps must be 9600")
    existing = read_json(run / "summary.json")
    require(existing["transformer_minus_original"]["phase"] == "test", "expected independent test phase")
    learned = load_learned(run, existing["transformer_minus_original"]["phase"])
    baselines, records = load_baselines(run, existing["transformer_minus_original"]["phase"])
    validate_digests(learned, baselines)
    summaries = recompute(learned, baselines)
    validate_summary(existing, summaries)
    rates = summary_rates(summaries)
    curves = load_curves(learned, freeze)
    scenarios = learned_scenario_rows(learned) + baseline_scenario_rows(records)
    require(len(scenarios) == len(LEARNED) * len(SPEEDS) * len(SEEDS) * len(SCENES)
            + len(BASELINES) * len(SPEEDS) * len(SCENES), "scenario row count differs")
    diagnostics = diagnostic_summary(scenarios, freeze["anchors"])
    # Nothing is written before all checks above, including the summary match.
    out.mkdir(parents=True, exist_ok=True)
    for artifact in ("freeze.json", "source.zip"):
        if not (out/artifact).exists():
            (out/artifact).write_bytes((source_dir/artifact).read_bytes())
    (out / "summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    write_csv(out / "scenarios.csv", SCENARIO_FIELDS, scenarios)
    write_csv(out / "diagnostics-by-speed.csv", tuple(diagnostics[0]), diagnostics)
    write_csv(out / "learning-curves.csv", CURVE_FIELDS, curves)
    write_figures(out, rates, curves, summaries)
    timing = ["", "## 本机每 400 个环境步的训练耗时", "",
              "各方法取四档速度、五个种子、每条训练曲线 24 次更新的平均值。"
              "本次固定取最后一步，未进行中途选模或为选模追加评估轨迹。"
              "CPU 负责策略和 NumPy 无线仿真，实验单元并发运行，表中为每个单元的实测墙钟秒数。",
              "", "| 方法 | rollout 秒 | PPO 更新秒 |", "|---|---:|---:|"]
    for actor in LEARNED:
        actor_rows = [r for r in curves if r["actor"] == actor]
        roll, update = [np.mean([r[k] for r in actor_rows]) for k in ("rollout_seconds", "update_seconds")]
        timing.append(f"| {LABELS[actor]} | {roll:.2f} | {update:.2f} |")
    (out / "report.md").write_text(report_text(summaries, rates, records, freeze) +
                                   "\n".join(timing) + "\n", encoding="utf8")
    print(f"wrote {out / 'report.md'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        export(args.run, args.out)
        return 0
    except ExportError as error:
        print(f"[sequential-confirmation] ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
