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

    report.md, summary.json, scenarios.csv, learning-curves.csv,
    sum-rate-vs-speed.{pdf,png}, training-curves.{pdf,png}

The frozen ``freeze.json`` is read-only and is never written or replaced.

Run from the repository root after the background evaluation is complete:

    .\.venv\Scripts\python.exe .\scripts\export_sequential_confirmation.py \
        --run analysis_outputs/paper_mobile/sequential_confirmation_107500 \
        --out reports/paper-mobile/sequential-confirmation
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
    "within_500ms",
)
CURVE_FIELDS = ("actor", "speed", "training_seed", "environment_steps", "sum_rate_mbps")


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
            require(source["initial_state_digest"] == digest,
                    f"{name} record {key}: digest differs from panel")
            rate = finite(record.get("planner_mbps" if name == "planner" else "fixed_mbps"),
                          f"{name} record {key}: rate")
            require(abs(rate - float(source["sum_rate_mbps"])) <= 1e-8,
                    f"{name} record {key}: panel rate differs from record")
            if name == "planner":
                finite(record.get("mean_decision_s"), f"{name} record {key}: mean latency")
                finite(record.get("p95_decision_s"), f"{name} record {key}: p95 latency")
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
                rows.extend({"actor": actor, "speed": speed, "training_seed": seed,
                             "environment_steps": step, "sum_rate_mbps": value}
                            for step, value in zip(steps, values, strict=True))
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
            }
            rows.append(row)
    return rows


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_figures(out: Path, rates: dict, curves: list[dict]) -> None:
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
        "每个学习策略 5 种子 × 20 场景 × 4 速度 = 60 个 cell。"
        "每条轨迹连续 200 步、100 秒，主指标为实际交付、JT 去重后的系统 Sum Rate。"
        "本报告只读取已完成的确认产物，未访问盲测或启动训练。", "",
        "## 四档速度绝对速率（Mbps）", "",
        "| 方法 | 0 m/s | 5 m/s | 15 m/s | 30 m/s |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in ("transformer", "track_mlp", "original", "planner", "fixed"):
        lines.append(f"| {LABELS[method]} | " + " | ".join(f"{v:.2f}" for v in rates[method]) + " |")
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
        "| 对照 | 斜率 [95% CI] | 0→5 同时区间 | 5→15 同时区间 | 15→30 同时区间 | 非正/总场景 |",
        "|---|---|---|---|---|---:|",
    ])
    for name, treatment, reference in CONTRASTS:
        summary = summaries[name]
        adjacent = summary["adjacent_familywise_ci95"]
        nonpositive = sum(row["gain"] <= 0.0 for row in summary["paired_scenes"])
        lines.append(
            f"| {LABELS[treatment]} − {LABELS[reference]} | "
            f"{summary['slope']:+.2f} [{summary['slope_ci95'][0]:+.2f}, {summary['slope_ci95'][1]:+.2f}] | "
            f"{summary['adjacent_mbps'][0]:+.2f} [{adjacent[0][0]:+.2f}, {adjacent[0][1]:+.2f}] | "
            f"{summary['adjacent_mbps'][1]:+.2f} [{adjacent[1][0]:+.2f}, {adjacent[1][1]:+.2f}] | "
            f"{summary['adjacent_mbps'][2]:+.2f} [{adjacent[2][0]:+.2f}, {adjacent[2][1]:+.2f}] | "
            f"{nonpositive}/{len(summary['paired_scenes'])} |")
    order_rows = []
    for index, speed in enumerate(SPEEDS):
        order = sorted(rates, key=lambda method: -rates[method][index])
        order_rows.append(order)
    strict = all(order == order_rows[0] for order in order_rows[1:]) and all(
        abs(rates[a][i] - rates[b][i]) > 1e-9
        for i in range(len(SPEEDS)) for a, b in zip(order_rows[i], order_rows[i][1:]))
    order_text = " > ".join(LABELS[name] for name in order_rows[0])
    lines.extend([
        "", "## 严格静态排序", "",
        f"各速度按均值降序为：**{order_text}**。"
        f"四档顺序{'一致且无并列' if strict else '并非严格一致'}（每个速度均按均值排序；"
        "该排序只是面板描述，不构成统计显著性或策略约束）。", "",
        "## 训练数据额外成本与测时限制", "",
        f"单列训练数据额外成本：`{freeze.get('shared_teacher_cost', '未登记')}`；"
        f"教师训练场景 `{freeze.get('teacher_training_scenes', '未登记')}`。"
        "所有学习策略复用同一份冻结序列解码器和 ridge 分数，没有为每个方法重新训练特征。", "",
        f"planner 的逐场 wall-clock 均值/P95 延迟在 `scenarios.csv` 中归档；"
        f"本次 planner 查询超过 500 ms 的记录共 "
        f"{sum(1 for record in records['planner'].values() if int(record.get('within_500ms', 0)) < HORIZON)}"
        "（`within_500ms` 小于 200 即存在超时查询），且延迟不抵扣吞吐。"
        "固定基线没有 planner 查询，延迟列不表示在线 planner 开销。", "",
        "**限制**：确认面板只有五个训练种子、二十个固定场景；不能外推为盲测或全体速度结论。"
        "静态排序、CI 和相邻区间均按训练种子×场景配对；延迟是本机 wall-clock 测量，"
        "不代表部署时限保证。", "",
        "## 生成文件", "",
        "- `summary.json`：六对主对照的复算结果（与输入 summary 完全一致）",
        "- `scenarios.csv`：逐场模式占比、CSI 年龄、前传诊断和基线延迟；基线缺失字段留空",
        "- `learning-curves.csv`、`training-curves.pdf/png`：5 个训练种子的训练曲线",
        "- `sum-rate-vs-speed.pdf/png`：四档速度的 100 秒平均 Sum Rate", "",
    ])
    return "\n".join(lines)


def export(run: Path, out: Path) -> None:
    run = run.resolve()
    out = out.resolve()
    require(out != run, "--out must not be the input run directory")
    freeze = read_json(run / "freeze.json")
    require(list(freeze.get("scenarios", ())) == list(SCENES), "freeze scenarios differ")
    require(list(freeze.get("seeds", ())) == list(SEEDS), "freeze seeds differ")
    require(list(freeze.get("speeds", ())) == list(SPEEDS), "freeze speeds differ")
    require(int(freeze.get("steps", -1)) == STEPS, "freeze steps must be 9600")
    existing = read_json(run / "summary.json")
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
    # Nothing is written before all checks above, including the summary match.
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    write_csv(out / "scenarios.csv", SCENARIO_FIELDS, scenarios)
    write_csv(out / "learning-curves.csv", CURVE_FIELDS, curves)
    write_figures(out, rates, curves)
    (out / "report.md").write_text(report_text(summaries, rates, records, freeze), encoding="utf8")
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
