#!/usr/bin/env python
"""Summarize the teacher-initialized PPO development comparison.

Inputs
------
``TEACHER_PPO_DIR``
    9600-step teacher-initialized + PPO development panel::

        registration.json
        v{speed}/{actor}_s{seed}/evaluation.json
        prefit/v{speed}/{actor}_s{seed}/prefit.json

    ``evaluation.json`` is the registered PPO result; ``prefit.json`` stores the
    closed-loop delivered Mbps of the same checkpoint *before* any PPO update
    (the teacher-distilled initial actor).

``ORDINARY_9600_DIR``
    Ordinary 9600-step development panel with exactly the same
    ``v{speed}/{actor}_s{seed}/evaluation.json`` cells.

The script validates that both panels contain exactly two actors, four speeds,
two training seeds (137 and 251), and the development scenarios 90500-90507,
with 100-second (200-step) episodes, identical initial-state digests, and the
shared-actor / ``team_rate`` / ``gamma=0`` / 9600-step configuration.

Comparisons
-----------
``report_paper_pairs.compute`` is reused for three paired comparisons:

* teacher+PPO vs ordinary, per architecture (transformer, matched MLP);
* teacher transformer+PPO vs teacher matched-MLP+PPO.

Each comparison yields per-speed absolute and relative gains, paired bootstrap
intervals, the weighted slope and adjacent differences. In addition the
``prefit.json`` scenarios are paired with the PPO evaluation scenarios to show
the fine-tune change on the same checkpoints and scenes. The prefit actor is a
teacher-distillation/fine-tune initialization without PPO; it is not an
equivalent reinforcement-learning comparator.

A separate record lists the supervised teacher cost (shared data across actors
and seeds, per-speed behavior simulation, labeled time points/profiles/channel
draws, 16 training + 4 diagnostic scenarios). This cost is additive to ordinary
training and must not be presented as an equal total-compute budget.

Outputs (Chinese ``result.md`` plus independent CSV/JSON files) contain no
absolute machine paths.

Usage::

    python scripts/report_teacher_development.py TEACHER_PPO_DIR ORDINARY_9600_DIR --out DIR
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_paper_pairs import compute  # noqa: E402

SPEEDS = (0, 5, 15, 30)
SEEDS = (137, 251)
ACTORS = ("transformer", "track_mlp")
SCENARIOS = list(range(90500, 90508))
PHASE = "validation"
EPISODE_SECONDS = 100
HORIZON = 200
PPO_STEPS = 9600
TEACHER_TRAINING_SCENARIOS = 16
TEACHER_DIAGNOSTIC_SCENARIOS = 4
BEHAVIOR_STEPS_PER_SPEED = 3200
LABEL_TIMEPOINTS_PER_SPEED = 160
PROFILES_PER_TIMEPOINT = 271
SELF_SAMPLED_CHANNELS = 8
ACTOR_LABEL = {"transformer": "Transformer", "track_mlp": "Matched MLP"}
ABS_PATH = re.compile(r"(?i)(?:^|[\s\"'=(,\[])(?:[a-z]:[\\/]|\\\\[^\\\s]+|/(?:home|users|mnt|tmp|opt|data|workspace|root)(?:/|$))")


class ReportError(RuntimeError):
    """Raised when a development panel does not match the registered format."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ReportError(message)


def as_float(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ReportError(f"{label}: expected a finite number, got {value!r}") from error
    require(math.isfinite(number), f"{label}: expected a finite number")
    return number


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReportError(f"cannot read {path.name}: {error}") from error


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def discover_cells(directory: Path, role: str) -> dict[tuple[str, int, int], Path]:
    """Return {(actor, speed, seed): evaluation.json}, rejecting stray layouts."""
    require(directory.is_dir(), f"{role} directory does not exist")
    cells: dict[tuple[str, int, int], Path] = {}
    for path in sorted(directory.rglob("evaluation.json")):
        parts = path.relative_to(directory).parts
        require(len(parts) == 3, f"{role}: unexpected evaluation.json layout {path.name}")
        match = re.fullmatch(r"v(\d+)", parts[0])
        require(match is not None, f"{role}: unexpected speed directory {parts[0]!r}")
        speed = int(match.group(1))
        cell = re.fullmatch(r"(.+)_s(\d+)", parts[1])
        require(cell is not None, f"{role}: unexpected cell directory {parts[1]!r}")
        actor, seed = cell.group(1), int(cell.group(2))
        require(speed in SPEEDS, f"{role}: unexpected speed {speed}")
        require(actor in ACTORS, f"{role}: unexpected actor {actor!r}")
        require(seed in SEEDS, f"{role}: unexpected training seed {seed}")
        key = (actor, speed, seed)
        require(key not in cells, f"{role}: duplicate evaluation cell {key}")
        cells[key] = path
    expected = {(actor, speed, seed) for actor in ACTORS for speed in SPEEDS for seed in SEEDS}
    require(set(cells) == expected,
            f"{role}: expected the two actors x four speeds x two seeds grid, got {sorted(cells)}")
    return cells


def check_evaluation(evaluation: dict, actor: str, speed: int, seed: int, role: str,
                     require_init: bool) -> None:
    config = evaluation.get("config")
    require(isinstance(config, dict), f"{role}: missing config for {actor} v{speed} s{seed}")
    require(config.get("paper_actor") == actor, f"{role}: paper_actor mismatch for {actor} v{speed}")
    require(as_float(config.get("ue_speed"), f"{role}: ue_speed") == float(speed),
            f"{role}: ue_speed mismatch for {actor} v{speed}")
    require(int(config.get("seed", -1)) == seed, f"{role}: seed mismatch for {actor} v{speed} s{seed}")
    require(int(config.get("num_env_steps", -1)) == PPO_STEPS,
            f"{role}: expected a {PPO_STEPS}-step PPO run for {actor} v{speed} s{seed}")
    require(int(config.get("paper_share_actor", -1)) == 1,
            f"{role}: expected a shared actor for {actor} v{speed} s{seed}")
    require(config.get("reward_mode") == "team_rate",
            f"{role}: expected team_rate reward for {actor} v{speed} s{seed}")
    require(as_float(config.get("gamma"), f"{role}: gamma") == 0.0,
            f"{role}: expected gamma=0 for {actor} v{speed} s{seed}")
    if require_init:
        init = config.get("paper_actor_init")
        digest = config.get("paper_actor_init_sha256")
        require(isinstance(init, str) and init, f"{role}: missing teacher initialization for {actor} v{speed} s{seed}")
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", digest) is not None,
                f"{role}: missing initialization checksum for {actor} v{speed} s{seed}")
    require(evaluation.get("evaluation_phase") == PHASE,
            f"{role}: expected validation phase for {actor} v{speed} s{seed}")
    require(evaluation.get("evaluation_seeds") == SCENARIOS,
            f"{role}: expected development scenarios 90500-90507 for {actor} v{speed} s{seed}")
    require(as_float(evaluation.get("objective_seconds"), f"{role}: objective_seconds") == float(EPISODE_SECONDS),
            f"{role}: expected 100-second episodes for {actor} v{speed} s{seed}")
    require(int(evaluation.get("horizon", -1)) == HORIZON,
            f"{role}: expected 200 steps for {actor} v{speed} s{seed}")
    scenarios = evaluation.get("scenarios")
    require(isinstance(scenarios, list) and len(scenarios) == len(SCENARIOS),
            f"{role}: expected eight scenarios for {actor} v{speed} s{seed}")
    for position, scene in enumerate(scenarios):
        require(isinstance(scene, dict), f"{role}: malformed scenario {position} for {actor} v{speed} s{seed}")
        require(int(scene.get("scenario_seed", -1)) == SCENARIOS[position],
                f"{role}: scenario order mismatch for {actor} v{speed} s{seed}")
        require(isinstance(scene.get("initial_state_digest"), str) and scene["initial_state_digest"],
                f"{role}: missing initial-state digest for {actor} v{speed} s{seed}")
        require(isinstance(scene.get("sum_rate_mbps"), (int, float))
                and math.isfinite(float(scene["sum_rate_mbps"])),
                f"{role}: missing delivered Mbps for {actor} v{speed} s{seed}")
    values = [float(scene["sum_rate_mbps"]) for scene in scenarios]
    require(abs(sum(values) / len(values) - float(evaluation.get("sum_rate_mbps", math.nan))) <= 1e-6,
            f"{role}: stored mean does not match scenarios for {actor} v{speed} s{seed}")


def load_panels(directory: Path, role: str, require_init: bool):
    cells = discover_cells(directory, role)
    panel: dict[tuple[int, int], dict] = {}
    evaluations: dict[tuple[str, int, int], dict] = {}
    for (actor, speed, seed), path in sorted(cells.items()):
        evaluation = read_json(path)
        check_evaluation(evaluation, actor, speed, seed, role, require_init)
        panel[(actor, speed, seed)] = evaluation
        evaluations[actor, speed, seed] = evaluation
    return panel, evaluations


def check_registration(directory: Path) -> dict:
    registration = read_json(directory / "registration.json")
    require(registration.get("training_seeds") == list(SEEDS),
            "registration.json training_seeds must be [137, 251]")
    require(registration.get("scenarios") == SCENARIOS,
            "registration.json scenarios must be 90500..90507")
    require(int(registration.get("ppo_steps", -1)) == PPO_STEPS,
            f"registration.json ppo_steps must be {PPO_STEPS}")
    prefit = registration.get("prefit")
    require(isinstance(prefit, dict), "registration.json missing prefit settings")
    require(prefit.get("epochs") == 40 and prefit.get("batch") == 256
            and as_float(prefit.get("lr"), "prefit lr") == 0.001
            and as_float(prefit.get("score_temperature_mbps"), "prefit temperature") == 5.0,
            "registration.json prefit settings do not match the defined JSON format")
    require(isinstance(prefit.get("device"), str) and prefit["device"],
            "registration.json prefit device is missing")
    training = registration.get("teacher_training_scenarios")
    diagnostic = registration.get("teacher_diagnostic_scenarios")
    require(isinstance(training, list) and len(training) == TEACHER_TRAINING_SCENARIOS,
            "registration.json must register 16 teacher training scenarios")
    require(isinstance(diagnostic, list) and len(diagnostic) == TEACHER_DIAGNOSTIC_SCENARIOS,
            "registration.json must register 4 teacher diagnostic scenarios")
    require(not set(training) & set(diagnostic), "teacher training/diagnostic scenarios overlap")
    cost = registration.get("extra_simulation_cost")
    require(isinstance(cost, str), "registration.json missing the supervised-cost record")
    lowered_cost = cost.lower()
    for token in ("3200", "160", "271", "8", "shared"):
        require(token in lowered_cost, f"supervised-cost record is missing {token!r}")
    behavior_steps = len(training) * HORIZON
    label_timepoints = len(training) * 10  # queried steps 19..199 every 20 steps
    require(behavior_steps == BEHAVIOR_STEPS_PER_SPEED,
            "registered teacher scenarios do not imply 3200 behavior steps per speed")
    require(label_timepoints == LABEL_TIMEPOINTS_PER_SPEED,
            "registered teacher scenarios do not imply 160 labeled time points per speed")
    return {
        "registration": registration,
        "teacher_training_scenarios": len(training),
        "teacher_diagnostic_scenarios": len(diagnostic),
        "behavior_steps_per_speed": behavior_steps,
        "label_timepoints_per_speed": label_timepoints,
        "profiles_per_timepoint": PROFILES_PER_TIMEPOINT,
        "self_sampled_channels": SELF_SAMPLED_CHANNELS,
        "shared_across_actors_and_seeds": "shared" in cost.lower(),
    }


def load_prefit(teacher: Path, actor: str, speed: int, seed: int) -> dict:
    path = teacher / "prefit" / f"v{speed}" / f"{actor}_s{seed}" / "prefit.json"
    require(path.is_file(), f"missing prefit.json for {actor} v{speed} s{seed}")
    data = read_json(path)
    require(data.get("actor") == actor and int(data.get("speed", -1)) == speed
            and int(data.get("training_seed", -1)) == seed,
            f"prefit.json identity mismatch for {actor} v{speed} s{seed}")
    scenarios = data.get("scenarios")
    require(isinstance(scenarios, list) and len(scenarios) == len(SCENARIOS),
            f"prefit.json must contain eight development scenarios for {actor} v{speed} s{seed}")
    for position, scene in enumerate(scenarios):
        require(int(scene.get("scenario", -1)) == SCENARIOS[position],
                f"prefit.json scenario order mismatch for {actor} v{speed} s{seed}")
        require(isinstance(scene.get("sum_rate_mbps"), (int, float))
                and math.isfinite(float(scene["sum_rate_mbps"])),
                f"prefit.json missing Mbps for {actor} v{speed} s{seed}")
    for name in ("diagnostic_mean_estimated_regret_mbps",
                 "best_constant_estimated_regret_mbps", "diagnostic_teacher_tie_accuracy"):
        require(isinstance(data.get(name), (int, float)) and math.isfinite(as_float(data.get(name), name)),
                f"prefit.json missing {name} for {actor} v{speed} s{seed}")
    return data


def compare_panels(left: dict, right: dict, label: str) -> dict:
    try:
        summary, rows = compute(left, right)
    except ValueError as error:
        raise ReportError(f"{label}: {error}") from error
    require(summary.get("phase") == PHASE and summary.get("scenario_seeds") == SCENARIOS
            and summary.get("training_seeds") == list(SEEDS)
            and list(summary.get("speeds") or []) == list(SPEEDS),
            f"{label}: unexpected paired panel metadata")
    gains = summary.get("gain_mbps")
    require(isinstance(gains, list) and len(gains) == len(SPEEDS)
            and all(math.isfinite(float(value)) for value in gains),
            f"{label}: non-finite per-speed gain")
    return {"summary": summary, "rows": rows}


def build(teacher_dir: Path, ordinary_dir: Path) -> dict:
    registration = check_registration(teacher_dir)
    teacher_panel, teacher_evals = load_panels(teacher_dir, "teacher panel", require_init=True)
    ordinary_panel, ordinary_evals = load_panels(ordinary_dir, "ordinary panel", require_init=False)

    # Every method/seed/actor must share the same initial radio/mobility state.
    digests = {}
    for source, evaluations in (("teacher", teacher_evals), ("ordinary", ordinary_evals)):
        for (actor, speed, seed), evaluation in evaluations.items():
            digests[(source, actor, speed, seed)] = [
                scene["initial_state_digest"] for scene in evaluation["scenarios"]]
    for key, values in digests.items():
        # A speed change also changes the initialized UE velocities and CSI correlation.
        reference = digests[("teacher", "transformer", key[2], SEEDS[0])]
        require(values == reference, f"initial-state digests differ for {key}")

    # Paired comparisons (report_paper_pairs.compute is the single source of truth).
    comparison_inputs = {
        "teacher_vs_ordinary:transformer": (
            {(v, s): teacher_panel[("transformer", v, s)] for v in SPEEDS for s in SEEDS},
            {(v, s): ordinary_panel[("transformer", v, s)] for v in SPEEDS for s in SEEDS},
        ),
        "teacher_vs_ordinary:track_mlp": (
            {(v, s): teacher_panel[("track_mlp", v, s)] for v in SPEEDS for s in SEEDS},
            {(v, s): ordinary_panel[("track_mlp", v, s)] for v in SPEEDS for s in SEEDS},
        ),
        "teacher_transformer_vs_track_mlp": (
            {(v, s): teacher_panel[("transformer", v, s)] for v in SPEEDS for s in SEEDS},
            {(v, s): teacher_panel[("track_mlp", v, s)] for v in SPEEDS for s in SEEDS},
        ),
    }
    comparisons = {name: compare_panels(left, right, name)
                   for name, (left, right) in comparison_inputs.items()}

    # Fine-tune change of the same checkpoints (PPO result minus prefit result).
    prefit_rows, prefit_summary = [], {}
    for actor in ACTORS:
        for speed in SPEEDS:
            per_seed = {}
            values_prefit, values_ppo, deltas = [], [], []
            for seed in SEEDS:
                prefit = load_prefit(teacher_dir, actor, speed, seed)
                ppo = teacher_panel[(actor, speed, seed)]["scenarios"]
                prefit_scenes = prefit["scenarios"]
                for position, scene in enumerate(ppo):
                    fitted = float(prefit_scenes[position]["sum_rate_mbps"])
                    trained = float(scene["sum_rate_mbps"])
                    delta = trained - fitted
                    values_prefit.append(fitted)
                    values_ppo.append(trained)
                    deltas.append(delta)
                    prefit_rows.append({
                        "actor": actor, "speed": speed, "train_seed": seed,
                        "scenario": SCENARIOS[position],
                        "prefit_mbps": f"{fitted:.6f}", "ppo_mbps": f"{trained:.6f}",
                        "finetune_delta_mbps": f"{delta:.6f}",
                    })
                per_seed[str(seed)] = sum(deltas[-len(ppo):]) / len(ppo)
            prefit_summary[f"{actor}:{speed}"] = {
                "actor": actor, "speed": speed,
                "prefit_mean_mbps": sum(values_prefit) / len(values_prefit),
                "ppo_mean_mbps": sum(values_ppo) / len(values_ppo),
                "finetune_delta_mean_mbps": sum(deltas) / len(deltas),
                "finetune_delta_by_seed_mbps": per_seed,
            }

    cost = {
        "teacher_ppo_steps": PPO_STEPS,
        "teacher_training_scenarios": registration["teacher_training_scenarios"],
        "teacher_diagnostic_scenarios": registration["teacher_diagnostic_scenarios"],
        "behavior_simulation_steps_per_speed": registration["behavior_steps_per_speed"],
        "label_timepoints_per_speed": registration["label_timepoints_per_speed"],
        "profiles_per_label_timepoint": registration["profiles_per_timepoint"],
        "self_sampled_channels_per_profile": registration["self_sampled_channels"],
        "shared_across_actors_and_training_seeds": registration["shared_across_actors_and_seeds"],
        "extra_channel_profile_evaluations_per_speed":
            registration["label_timepoints_per_speed"] * registration["profiles_per_timepoint"]
            * registration["self_sampled_channels"],
        "note": ("监督教师采集与蒸馏是在普通训练之外的额外成本；即使 PPO 步数同为 9600，"
                 "也不能宣称两者总计算预算相等"),
    }
    require(not ABS_PATH.search(json.dumps(cost, ensure_ascii=False)),
            "supervised-cost record unexpectedly contains a machine path")
    return {
        "registration": registration,
        "teacher_panel": teacher_panel,
        "ordinary_panel": ordinary_panel,
        "comparisons": comparisons,
        "prefit_rows": prefit_rows,
        "prefit_summary": prefit_summary,
        "cost": cost,
        "digest_scene_count": len(SCENARIOS),
        "cell_count": len(teacher_panel),
    }


def comparison_rows(name: str, result: dict) -> list[dict]:
    summary = result["summary"]
    rows = []
    for index, speed in enumerate(SPEEDS):
        gain_ci = summary["gain_ci95"][index]
        percent_ci = summary["gain_percent_ci95"][index]
        rows.append({
            "comparison": name,
            "speed": speed,
            "reference_mbps": f"{float(summary['reference_mbps'][index]):.6f}",
            "treatment_mbps": f"{float(summary['treatment_mbps'][index]):.6f}",
            "absolute_gain_mbps": f"{float(summary['gain_mbps'][index]):.6f}",
            "gain_ci95_low_mbps": f"{float(gain_ci[0]):.6f}",
            "gain_ci95_high_mbps": f"{float(gain_ci[1]):.6f}",
            "relative_gain_percent": f"{float(summary['gain_percent'][index]):.6f}",
            "relative_ci95_low_percent": f"{float(percent_ci[0]):.6f}",
            "relative_ci95_high_percent": f"{float(percent_ci[1]):.6f}",
        })
    return rows


def fmt(value: float) -> str:
    return f"{value:+.2f}"


def render_markdown(built: dict) -> str:
    comparisons = built["comparisons"]
    lines = [
        "# Teacher 初始化 + PPO 开发集汇总", "",
        "两个面板均为 2 个 Actor × 4 个速度 × 训练种子 137/251，开发场景 90500–90507，"
        "100 秒（200 步）连续轨迹；初始布局/digest、共享 Actor、team_rate 奖励与 gamma=0 配置均已核对。", "",
        "## Teacher+PPO 对普通同架构", "",
        "| Actor | 速度 | Teacher+PPO Mbps | 普通 9600 Mbps | 绝对差 Mbps | 配对 95% 区间 | 相对差 % |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for actor in ACTORS:
        result = comparisons[f"teacher_vs_ordinary:{actor}"]
        summary = result["summary"]
        for index, speed in enumerate(SPEEDS):
            interval = f"[{summary['gain_ci95'][index][0]:.2f}, {summary['gain_ci95'][index][1]:.2f}]"
            lines.append(
                f"| {ACTOR_LABEL[actor]} | {speed} | {summary['treatment_mbps'][index]:.2f} "
                f"| {summary['reference_mbps'][index]:.2f} | {summary['gain_mbps'][index]:+.2f} "
                f"| {interval} | {summary['gain_percent'][index]:+.2f} |")
    cross = comparisons["teacher_transformer_vs_track_mlp"]["summary"]
    lines.extend(["", "## Teacher+PPO 内 Transformer 对匹配 MLP", "",
                  "| 速度 | Transformer Mbps | 匹配 MLP Mbps | 绝对差 Mbps | 配对 95% 区间 | 相对差 % |",
                  "|---:|---:|---:|---:|---|---:|"])
    for index, speed in enumerate(SPEEDS):
        interval = f"[{cross['gain_ci95'][index][0]:.2f}, {cross['gain_ci95'][index][1]:.2f}]"
        lines.append(
            f"| {speed} | {cross['treatment_mbps'][index]:.2f} | {cross['reference_mbps'][index]:.2f} "
            f"| {cross['gain_mbps'][index]:+.2f} | {interval} | {cross['gain_percent'][index]:+.2f} |")
    adjacent_parts = [
        f"{ACTOR_LABEL[actor]} 对普通 " + ", ".join(
            f"{value:+.2f}" for value in comparisons[f"teacher_vs_ordinary:{actor}"]["summary"]["adjacent_mbps"])
        for actor in ACTORS
    ]
    adjacent_parts.append("Teacher Transformer−MLP " + ", ".join(
        f"{value:+.2f}" for value in cross["adjacent_mbps"]))
    adjacent = "；".join(adjacent_parts)
    lines.extend(["", f"整体斜率：teacher+PPO TF−MLP 为 {cross['slope']:+.2f} Mbps/(m/s)；"
                      f"teacher+PPO 对普通（Transformer）为 "
                      f"{comparisons['teacher_vs_ordinary:transformer']['summary']['slope']:+.2f}；"
                      f"（匹配 MLP）为 "
                      f"{comparisons['teacher_vs_ordinary:track_mlp']['summary']['slope']:+.2f}。",
                      f"相邻差（v0→v5, v5→v15, v15→v30，Mbps）：{adjacent}。", "",
                  "## 从相同蒸馏权重开始的 PPO 微调", "",
                  "prefit 列使用纯监督蒸馏后的权重。PPO 列使用从该权重继续训练 9,600 步的策略。"
                  "最后一列是两者在相同开发轨迹上的吞吐差。", "",
                  "| Actor | 速度 | prefit Mbps | PPO Mbps | 微调变化 Mbps |",
                  "|---|---:|---:|---:|---:|"])
    for actor in ACTORS:
        for speed in SPEEDS:
            item = built["prefit_summary"][f"{actor}:{speed}"]
            lines.append(f"| {ACTOR_LABEL[actor]} | {speed} | {item['prefit_mean_mbps']:.2f} "
                         f"| {item['ppo_mean_mbps']:.2f} | {item['finetune_delta_mean_mbps']:+.2f} |")
    cost = built["cost"]
    lines.extend([
        "", "## 监督训练额外成本（独立记录）", "",
        f"- 教师数据在 Actor 与训练种子间共享（每速度一次采集）；训练场景 {cost['teacher_training_scenarios']} 场、"
        f"诊断场景 {cost['teacher_diagnostic_scenarios']} 场。",
        f"- 每速度：{cost['behavior_simulation_steps_per_speed']} 个行为仿真步；"
        f"{cost['label_timepoints_per_speed']} 个标签时点 × {cost['profiles_per_label_timepoint']} 个配置 × "
        f"{cost['self_sampled_channels_per_profile']} 条自采样信道。",
        f"- 这些额外的教师采集/蒸馏成本在 9600 步 PPO 之外，且不作用于普通方法；"
        "不能宣称两者总计算预算相等。", "",
        "## 文件", "",
        "- `result.md`、`comparisons.json`、`teacher_vs_ordinary.csv`、"
        "`teacher_transformer_vs_track_mlp.csv`、`paired_scenes.csv`、"
        "`prefit_finetune.csv`、`prefit_finetune.json`、`training_cost.json`。", "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize teacher-initialized PPO development panels.")
    parser.add_argument("teacher_ppo_dir", type=Path)
    parser.add_argument("ordinary_9600_dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args(argv)
    teacher_dir = arguments.teacher_ppo_dir.resolve()
    ordinary_dir = arguments.ordinary_9600_dir.resolve()
    output = arguments.out.resolve()
    try:
        built = build(teacher_dir, ordinary_dir)
    except (ReportError, ValueError) as error:
        print(f"[report] ERROR: {error}", file=sys.stderr)
        return 1

    output.mkdir(parents=True, exist_ok=True)
    comparison_table = []
    paired = []
    for name, result in built["comparisons"].items():
        comparison_table.extend(comparison_rows(name, result))
        paired.extend(dict(comparison=name, **row) for row in result["rows"])
    write_csv(output / "teacher_vs_ordinary.csv",
              [row for row in comparison_table if row["comparison"].startswith("teacher_vs_ordinary")],
              list(comparison_table[0]))
    write_csv(output / "teacher_transformer_vs_track_mlp.csv",
              [row for row in comparison_table if row["comparison"] == "teacher_transformer_vs_track_mlp"],
              list(comparison_table[0]))
    write_csv(output / "paired_scenes.csv", paired, list(paired[0]))
    write_csv(output / "prefit_finetune.csv", built["prefit_rows"], list(built["prefit_rows"][0]))

    payload = {
        "panels": {"teacher": teacher_dir.name, "ordinary": ordinary_dir.name},
        "verification": {
            "actors": list(ACTORS), "speeds": list(SPEEDS), "training_seeds": list(SEEDS),
            "scenarios": SCENARIOS, "episode_seconds": EPISODE_SECONDS, "horizon": HORIZON,
            "ppo_steps": PPO_STEPS, "same_initial_digests": True,
            "cells_per_panel": built["cell_count"],
        },
        "comparisons": {name: result["summary"] for name, result in built["comparisons"].items()},
        "prefit_finetune": built["prefit_summary"],
        "training_cost": built["cost"],
        "note": "prefit is teacher-distilled initialization without PPO, not an RL comparator.",
    }
    write_json(output / "comparisons.json", payload)
    write_json(output / "prefit_finetune.json", built["prefit_summary"])
    write_json(output / "training_cost.json", built["cost"])
    (output / "result.md").write_text(render_markdown(built), encoding="utf8")
    for path in output.iterdir():
        if path.is_file() and path.suffix in (".md", ".json", ".csv"):
            require_clean = ABS_PATH.search(path.read_text(encoding="utf8"))
            if require_clean is not None:
                print(f"[report] ERROR: machine path leaked into {path.name}", file=sys.stderr)
                return 1
    print(f"[report] wrote {len(list(output.iterdir()))} files to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
