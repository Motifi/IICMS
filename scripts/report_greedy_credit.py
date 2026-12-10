#!/usr/bin/env python
r"""Paired report for the greedy-prefix training experiment.

The candidate run directory must contain ``scenes.csv``, ``registration.json``
and ``paired.json``.  The fixed sampling-branch reference is
``reports/paper-mobile/development/sequential-centered-updates/scenes.csv``.

Comparisons
-----------
* candidate same-actor Transformer vs sampling-branch Transformer;
* candidate same-actor MLP vs sampling-branch MLP;
* candidate Transformer vs candidate MLP;
* candidate Transformer vs its initial 9600-step Transformer
  (``sequential-decoder/scenes.csv``, ``sequential=1``);
* candidate Transformer vs paper MAPPO (registered development reference).

All comparisons are paired on speed, training seed, scenario and digest, use
``scripts.report_paper_pairs.compute`` for the standard paired summary, and add
the difference-in-differences interaction

    (candidate TF - sampling TF) - (candidate MLP - sampling MLP)

with a seed/scene-paired bootstrap interval.  ``--split-credit`` selects the
split-credit candidate registration (``split_credit=true``,
``greedy_credit=false``); ``--power-context`` selects the power-context
registration (``power_context=true``, ``split_credit=false``,
``greedy_credit=false``, ``new_parameters=270``); the two opt-in modes are
mutually exclusive.  Without either flag the original greedy-credit
registration continues to require ``greedy_credit=true``.  All modes share
exactly the same contrasts, scenes, pairing and interaction calculation.  Only
the supplied ``--out`` directory is written.  No training, blind-test access,
or Git operations.

Run (original mode):
    .\.venv\Scripts\python.exe .\scripts\report_greedy_credit.py --run analysis_outputs/paper_mobile/greedy_prefix_credit_v1 --out reports/paper-mobile/development/greedy-prefix-credit
Run (split-credit mode):
    .\.venv\Scripts\python.exe .\scripts\report_greedy_credit.py --split-credit --run analysis_outputs/paper_mobile/mode_size_credit_v1 --out reports/paper-mobile/development/mode-size-credit
Run (power-context mode):
    .\.venv\Scripts\python.exe .\scripts\report_greedy_credit.py --power-context --run analysis_outputs/paper_mobile/peer_power_context_v1 --out reports/paper-mobile/development/peer-power-context
Validation:
    .\.venv\Scripts\python.exe -m unittest discover -s tests -p test_greedy_credit_report.py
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
SCENES = tuple(range(90500, 90508))
ACTORS = ("transformer", "track_mlp")
SCENE_FIELDS = ("speed", "train_seed", "actor", "scenario", "digest", "rate_mbps",
                "nonanchor_decisions")
SAMPLING_DIR = ROOT / "reports" / "paper-mobile" / "development" / "sequential-centered-updates"
INITIAL_SCENES = ROOT / "reports" / "paper-mobile" / "development" / "sequential-decoder" / "scenes.csv"
INITIAL_FIELDS = SCENE_FIELDS + ("sequential",)
PAPER_PANEL = SAMPLING_DIR.parent / "paper-validation-reference.json"
CONTRASTS = (
    ("candidate_tf_vs_sampling_tf", "candidate TF", "sampling TF"),
    ("candidate_mlp_vs_sampling_mlp", "candidate MLP", "sampling MLP"),
    ("candidate_tf_vs_candidate_mlp", "candidate TF", "candidate MLP"),
    ("candidate_tf_vs_initial_tf", "candidate TF", "initial TF"),
    ("candidate_tf_vs_paper_mappo", "candidate TF", "paper MAPPO"),
)


class ReportError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ReportError(message)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path, fields: tuple[str, ...], label: str) -> list[dict]:
    require(path.is_file(), f"{label}: missing {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None and set(reader.fieldnames) == set(fields),
                f"{label}: wrong fields")
        rows = list(reader)
    require(rows, f"{label}: empty CSV")
    return rows


def parse_rate(value, label: str) -> float:
    try:
        rate = float(value)
    except (TypeError, ValueError) as error:
        raise ReportError(f"{label}: malformed rate {value!r}") from error
    require(math.isfinite(rate) and rate >= 0.0, f"{label}: rate must be finite non-negative")
    return rate


def validate_credit_mode(candidate: dict, split_credit: bool = False,
                         power_context: bool = False) -> str:
    """Validate an opt-in experiment registration without breaking old runs."""
    require(not (split_credit and power_context),
            "--split-credit and --power-context are mutually exclusive")
    if power_context:
        require(candidate.get("power_context") is True,
                "power-context mode requires candidate registration power_context=true")
        require(candidate.get("split_credit") is False,
                "power-context mode requires candidate registration split_credit=false")
        require(candidate.get("greedy_credit") is False,
                "power-context mode requires candidate registration greedy_credit=false")
        return "power_context"
    if split_credit:
        require(candidate.get("split_credit") is True,
                "split-credit mode requires candidate registration split_credit=true")
        require(candidate.get("greedy_credit") is False,
                "split-credit mode requires candidate registration greedy_credit=false")
        require(candidate.get("power_context") is not True,
                "split-credit mode requires a non-power-context registration")
        return "split_credit"
    require(candidate.get("greedy_credit") is True,
            "greedy-credit mode requires candidate registration greedy_credit=true")
    require(candidate.get("split_credit") is not True,
            "greedy-credit mode requires a non-split candidate registration")
    require(candidate.get("power_context") is not True,
            "greedy-credit mode requires a non-power-context candidate registration")
    return "greedy_credit"


def validate_architecture(candidate: dict, sampling: dict, credit_mode: str) -> None:
    for key in ("train_backbone", "center_updates", "centering_bank_size"):
        require(candidate.get(key) == sampling.get(key),
                f"architecture differs on {key}")
    if credit_mode == "power_context":
        # The power-context candidate intentionally changes both adapter input
        # features and capacity: 180 -> 270 parameters.
        require(candidate.get("new_parameters") == 270,
                "power-context candidate must have 270 adapter parameters")
        require(sampling.get("new_parameters") == 180,
                "sampling reference must have 180 adapter parameters")
    else:
        require(candidate.get("new_parameters") == sampling.get("new_parameters"),
                "architecture differs on new_parameters")


def experiment_metadata(credit_mode: str) -> dict:
    if credit_mode == "power_context":
        return {
            "credit_mode": "power_context",
            "comparison_scope": "identical contrasts, scenes, seeds, pairing and interaction as greedy-credit",
            "same_random_sampled_peers": True,
            "only_changed": ("peer power-context features and adapter capacity 180 -> 270; "
                             "features and capacity change together; TF and MLP use the same increment"),
            "features_and_capacity_co_vary": True,
            "tf_mlp_increment_same": True,
            "adapter_parameters": {"sampling": 180, "candidate": 270, "delta": 90},
            "peers": "same random sampled peers (common uniforms)",
        }
    if credit_mode == "split_credit":
        return {
            "credit_mode": "split_credit",
            "comparison_scope": "identical contrasts, scenes, seeds, pairing and interaction as greedy-credit",
            "same_random_sampled_peers": True,
            "only_changed": "PPO clipping/advantage for mode and within-mode size",
            "peers": "sampled centered-update reference and candidate share UE order and random uniforms; action probabilities can diverge after updating",
        }
    return {
        "credit_mode": "greedy_credit",
        "comparison_scope": "greedy-prefix paired report",
        "same_random_sampled_peers": False,
        "only_changed": "not applicable to the original greedy-credit mode",
        "peers": "greedy behavior and downstream reactions",
    }


def validate_registration(candidate: dict, sampling: dict) -> dict:
    for key in ("new_steps", "seeds", "eval_scenes"):
        require(key in candidate, f"candidate registration lacks {key}")
        require(candidate[key] == sampling.get(key),
                f"candidate/sampling registration differ on {key}")
    require(int(candidate["new_steps"]) > 0, "new_steps must be positive")
    require(tuple(candidate["seeds"]) == (137, 251),
            "candidate registration must use training seeds 137 and 251")
    require(tuple(candidate["eval_scenes"]) == SCENES,
            "candidate registration scenes must be 90500-90507")
    # The sampling branch is the paired baseline; all shared optimization
    # budgets must be identical if both registrations expose them.
    for key in ("training_pool", "rollout", "epochs", "minibatches", "lr", "backbone_lr",
                "clip", "entropy", "focal_users", "profiles_per_training_step"):
        if key in candidate and key in sampling:
            require(candidate[key] == sampling[key],
                    f"candidate/sampling registration differ on {key}")
    return {
        "new_steps": int(candidate["new_steps"]),
        "seeds": [int(v) for v in candidate["seeds"]],
        "eval_scenes": [int(v) for v in candidate["eval_scenes"]],
    }


def validate_scenes(rows: list[dict], label: str) -> dict:
    expected = {(speed, seed, actor, scene)
                for speed in SPEEDS for seed in (137, 251)
                for actor in ACTORS for scene in SCENES}
    seen = {}
    for index, row in enumerate(rows, start=2):
        try:
            speed = int(row["speed"])
            seed = int(row["train_seed"])
            scene = int(row["scenario"])
        except (TypeError, ValueError) as error:
            raise ReportError(f"{label} row {index}: malformed key") from error
        actor = row["actor"]
        require(actor in ACTORS and speed in SPEEDS and seed in (137, 251) and scene in SCENES,
                f"{label} row {index}: value outside the development grid")
        digest = row["digest"]
        require(len(digest) == 64, f"{label} row {index}: malformed digest")
        key = (speed, seed, actor, scene)
        require(key not in seen, f"{label}: duplicate cell {key}")
        seen[key] = {
            "rate": parse_rate(row["rate_mbps"], f"{label} row {index}"),
            "digest": digest,
        }
    require(set(seen) == expected, f"{label}: incomplete grid")
    require(len(seen) == 128, f"{label}: expected 128 cells")
    return seen


def validate_initial(rows: list[dict]) -> dict:
    selected = [row for row in rows if row["sequential"] == "1" and row["actor"] == "transformer"]
    require(len(selected) == 64, "initial sequential=1 Transformer: expected 64 cells")
    expected = {(speed, seed, scene)
                for speed in SPEEDS for seed in (137, 251) for scene in SCENES}
    seen = {}
    for index, row in enumerate(selected, start=2):
        try:
            speed = int(row["speed"])
            seed = int(row["train_seed"])
            scene = int(row["scenario"])
        except (TypeError, ValueError) as error:
            raise ReportError(f"initial row {index}: malformed key") from error
        require(row["actor"] == "transformer", "initial sequential=1 must be Transformer")
        require(speed in SPEEDS and seed in (137, 251) and scene in SCENES,
                "initial row outside the development grid")
        require(len(row["digest"]) == 64, "initial row has malformed digest")
        key = (speed, seed, scene)
        require(key not in seen, f"initial: duplicate cell {key}")
        seen[key] = {
            "rate": parse_rate(row["rate_mbps"], f"initial row {index}"),
            "digest": row["digest"],
        }
    require(set(seen) == expected, "initial sequential=1 Transformer: incomplete grid")
    return seen


def load_paper_cells() -> dict:
    source = json.loads(PAPER_PANEL.read_text(encoding="utf8"))
    cells = {(e["config"]["ue_speed"],e["config"]["seed"]):e for e in source}
    require(set(cells) == {(speed, seed) for speed in SPEEDS for seed in (137, 251)},
            "paper panel has the wrong speed/seed grid")
    return cells


def template_for(paper_cells: dict, speed: int, seed: int) -> dict:
    # panel() keys use float speeds from the evaluation config.
    template = paper_cells.get((speed, seed)) or paper_cells.get((float(speed), seed))
    require(template is not None, f"missing paper template v{speed} s{seed}")
    require(int(template.get("horizon", -1)) == 200
            and float(template.get("objective_seconds", -1)) == 100.0,
            "reference template is not 200 steps / 100 seconds")
    require(template.get("evaluation_seeds") == list(SCENES),
            "reference template scenes differ")
    return template


def make_cell(template: dict, rates: dict, digests: dict, label: str) -> dict:
    scenarios = []
    for original in template["scenarios"]:
        scene = int(original["scenario_seed"])
        rate = rates.get(scene)
        require(rate is not None, f"{label}: missing scene {scene}")
        require(digests.get(scene) == original["initial_state_digest"],
                f"{label}: digest mismatch at scene {scene}")
        scenarios.append(original | {"sum_rate_mbps": float(rate)})
    cell = dict(template)
    cell["scenarios"] = scenarios
    cell["sum_rate_mbps"] = float(np.mean([s["sum_rate_mbps"] for s in scenarios]))
    return cell


def build_all_panels(candidate: dict, sampling: dict, initial: dict, paper_cells: dict):
    panels = {
        "candidate_tf": {}, "candidate_mlp": {}, "sampling_tf": {}, "sampling_mlp": {},
        "initial_tf": {}, "paper": {},
    }
    for speed in SPEEDS:
        for seed in (137, 251):
            template = template_for(paper_cells, speed, seed)

            def rates(data, actor):
                return {s: data[speed, seed, actor, s]["rate"] for s in SCENES}

            def digests(data, actor):
                return {s: data[speed, seed, actor, s]["digest"] for s in SCENES}

            panels["candidate_tf"][speed, seed] = make_cell(
                template, rates(candidate, "transformer"), digests(candidate, "transformer"),
                "candidate TF")
            panels["candidate_mlp"][speed, seed] = make_cell(
                template, rates(candidate, "track_mlp"), digests(candidate, "track_mlp"),
                "candidate MLP")
            panels["sampling_tf"][speed, seed] = make_cell(
                template, rates(sampling, "transformer"), digests(sampling, "transformer"),
                "sampling TF")
            panels["sampling_mlp"][speed, seed] = make_cell(
                template, rates(sampling, "track_mlp"), digests(sampling, "track_mlp"),
                "sampling MLP")
            panels["initial_tf"][speed, seed] = make_cell(
                template, {s: initial[speed, seed, s]["rate"] for s in SCENES},
                {s: initial[speed, seed, s]["digest"] for s in SCENES}, "initial TF")
            # Paper cells are actual registered evaluation cells.
            paper = paper_cells.get((speed, seed)) or paper_cells.get((float(speed), seed))
            panels["paper"][speed, seed] = paper
    return panels


def bootstrap_ci(values: np.ndarray, draws: int = 10000, seed: int = 811):
    values = np.asarray(values, dtype=float)
    require(values.ndim == 3 and values.size > 0, "interaction expects speed/seed/scene")
    nseeds, nscenes = values.shape[1], values.shape[2]
    rng = np.random.default_rng(seed)
    it = rng.integers(nseeds, size=(draws, nseeds, 1))
    isc = rng.integers(nscenes, size=(draws, 1, nscenes))
    samples = values[:, it, isc].mean(axis=(2, 3))
    per_speed = values.mean(axis=(1, 2))
    per_speed_ci = np.percentile(samples, [2.5, 97.5], axis=1).T
    overall = float(values.mean())
    overall_ci = np.percentile(samples.mean(axis=0), [2.5, 97.5])
    return per_speed, per_speed_ci, overall, [float(x) for x in overall_ci]


def interaction_summary(interaction: np.ndarray) -> dict:
    per_speed, per_speed_ci, overall, overall_ci = bootstrap_ci(interaction)
    by_speed = {}
    for index, speed in enumerate(SPEEDS):
        by_speed[str(speed)] = {"mean_mbps": float(per_speed[index]),
                                "ci95": [float(x) for x in per_speed_ci[index]]}
    return {"definition": "(candidate TF - sampling TF) - (candidate MLP - sampling MLP)",
            "overall_mean_mbps": overall, "overall_ci95": overall_ci,
            "by_speed": by_speed}


def rates_by_speed(candidate: dict, sampling: dict, initial: dict) -> np.ndarray:
    interaction = np.empty((len(SPEEDS), 2, len(SCENES)), dtype=float)
    for i, speed in enumerate(SPEEDS):
        for j, seed in enumerate((137, 251)):
            for k, scene in enumerate(SCENES):
                tf_change = (candidate[speed, seed, "transformer", scene]["rate"] -
                             sampling[speed, seed, "transformer", scene]["rate"])
                mlp_change = (candidate[speed, seed, "track_mlp", scene]["rate"] -
                              sampling[speed, seed, "track_mlp", scene]["rate"])
                interaction[i, j, k] = tf_change - mlp_change
    return interaction


def verify_candidate_paired(candidate_paired: dict, summaries: dict) -> dict:
    require(isinstance(candidate_paired, dict), "candidate paired.json must be an object")
    errors = {}
    mapping = {
        "matched_mlp": "candidate_tf_vs_candidate_mlp",
        "initial_tf": "candidate_tf_vs_initial_tf",
        "paper": "candidate_tf_vs_paper_mappo",
    }
    for key, contrast in mapping.items():
        require(key in candidate_paired, f"candidate paired.json lacks {key}")
        expected = candidate_paired[key]
        actual = summaries[contrast]
        for field in ("reference_mbps", "treatment_mbps", "gain_mbps", "gain_ci95",
                      "gain_percent", "gain_percent_ci95", "adjacent_mbps",
                      "adjacent_ci95"):
            left = np.asarray(actual[field], dtype=float)
            right = np.asarray(expected[field], dtype=float)
            require(left.shape == right.shape, f"paired {key}.{field} shape differs")
            difference = float(np.max(np.abs(left - right)))
            errors[f"{key}.{field}"] = difference
            require(difference <= 1e-8, f"paired {key}.{field} differs")
    return {"max_abs_error": max(errors.values()), "fields": errors}


def write_outputs(out: Path, summaries: dict, interaction: dict, verification: dict,
                  budget: dict, candidate_paired: dict, credit_mode: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fields = ("contrast", "speed", "reference_mbps", "treatment_mbps", "absolute_gain_mbps",
              "abs_ci95_low", "abs_ci95_high", "relative_gain_percent",
              "rel_ci95_low", "rel_ci95_high", "adjacent_speed_change_mbps",
              "adjacent_direction", "slope_mbps_per_speed", "slope_ci95_low",
              "slope_ci95_high")
    with (out / "attribution.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for contrast, _, _ in CONTRASTS:
            summary = summaries[contrast]
            adjacent = summary["adjacent_mbps"]
            for index, speed in enumerate(SPEEDS):
                writer.writerow({
                    "contrast": contrast, "speed": speed,
                    "reference_mbps": f"{summary['reference_mbps'][index]:.6f}",
                    "treatment_mbps": f"{summary['treatment_mbps'][index]:.6f}",
                    "absolute_gain_mbps": f"{summary['gain_mbps'][index]:+.6f}",
                    "abs_ci95_low": f"{summary['gain_ci95'][index][0]:+.6f}",
                    "abs_ci95_high": f"{summary['gain_ci95'][index][1]:+.6f}",
                    "relative_gain_percent": f"{summary['gain_percent'][index]:+.6f}",
                    "rel_ci95_low": f"{summary['gain_percent_ci95'][index][0]:+.6f}",
                    "rel_ci95_high": f"{summary['gain_percent_ci95'][index][1]:+.6f}",
                    "adjacent_speed_change_mbps": ("" if index + 1 >= len(SPEEDS)
                                                   else f"{adjacent[index]:+.6f}"),
                    "adjacent_direction": ("" if index + 1 >= len(SPEEDS)
                                           else ("up" if adjacent[index] > 0 else
                                                 "down" if adjacent[index] < 0 else "flat")),
                    "slope_mbps_per_speed": f"{summary['slope']:+.6f}",
                    "slope_ci95_low": f"{summary['slope_ci95'][0]:+.6f}",
                    "slope_ci95_high": f"{summary['slope_ci95'][1]:+.6f}",
                })
    with (out / "interaction.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("speed", "interaction_mean_mbps",
                                                    "interaction_ci95_low",
                                                    "interaction_ci95_high"))
        writer.writeheader()
        for speed in SPEEDS:
            item = interaction["by_speed"][str(speed)]
            writer.writerow({"speed": speed, "interaction_mean_mbps": f"{item['mean_mbps']:+.6f}",
                             "interaction_ci95_low": f"{item['ci95'][0]:+.6f}",
                             "interaction_ci95_high": f"{item['ci95'][1]:+.6f}"})
    summary_payload = {
        "budget": budget, "verification": verification,
        "experiment": experiment_metadata(credit_mode),
        "candidate_paired": candidate_paired,
        "contrasts": summaries, "interaction": interaction,
    }
    (out / "summary.json").write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf8")
    title = ("# Power-context 候选配对报告" if credit_mode == "power_context" else
             "# Split-credit 候选配对报告" if credit_mode == "split_credit" else
             "# Greedy-prefix 候选配对报告")
    if credit_mode == "power_context":
        method_text = (
            "两种 Actor 均从已登记的 9,600 步 MAPPO 策略继续训练。每个时隙对两个 UE 各自枚举九个动作；"
            "其余 UE 按当前策略采样，候选与原联合裁剪对照使用相同的 UE 顺序和均匀随机数。"
            "power-context 在既有 peer-context adapter 上同时增加 peer power 特征，"
            "并将 adapter 参数从 **180 增至 270**；TF 与 MLP 使用相同的增量。")
    elif credit_mode == "split_credit":
        method_text = (
            "两种 Actor 均从已登记的 9,600 步 MAPPO 策略继续训练。每个时隙对两个 UE 各自枚举九个动作；"
            "其余 UE 按当前策略采样，候选与原联合裁剪对照使用相同的 UE 顺序和均匀随机数。"
            "训练更新**仅更改 mode 与 within-mode size 的 PPO clipping/advantage**。")
    else:
        method_text = (
            "两种 Actor 均从已登记的 9,600 步 MAPPO 策略继续训练。每个时隙对两个 UE 各自枚举九个动作，"
            "其他 UE 与后续响应使用部署时的贪心规则。更新仍采用基于全部动作价值的裁剪目标。")
    lines = [
        title, "",
        method_text
        + f"注册预算 new_steps={budget['new_steps']}，训练种子 {budget['seeds']}，"
        f"评估场景 90500–90507，每条轨迹 200 步（100 秒）。", "",
        "所有对照按速度/训练种子/场景/digest 精确配对；区间按训练种子与场景配对重抽样 10000 次，"
        "不以决策步为独立重复。候选 paired.json 的均值核对最大绝对差："
        f"{verification['max_abs_error']:.3e} Mbps。", "",
    ]
    if credit_mode == "power_context":
        lines.extend([
            "## Power-context 方法与归因边界", "",
            "本实验与 sequential-centered-updates 对照共享训练预算、场景、种子、配对和 interaction 估计；"
            "唯一预期的结构性差异是 adapter 参数从 180 增至 270。"
            "**特征和容量同时变化**：新增 peer power context 特征，同时 adapter 容量增加，"
            "因此不能把差异单独归因于特征工程或容量。"
            "TF 和 MLP 使用**相同的 adapter 增量（+90）**，所以候选 TF−MLP 的差值仍用于架构比较。", "",
        ])
    elif credit_mode == "split_credit":
        lines.extend([
            "## Split-credit 解释边界", "",
            "分开裁剪与联合裁剪使用相同的采样规则。两种策略更新后，同一随机数可以产生不同的动作。", "",
        ])
    lines.extend([
        "## 主对照（Mbps [95% CI]）", "",
        "| 对照 | 速度 | 参考 | 处理 | 绝对差 | 相对差 % | 相邻方向 | 斜率 [95% CI] |",
        "|---|---:|---:|---:|---|---:|---|---|",
    ])
    for contrast, _, _ in CONTRASTS:
        summary = summaries[contrast]
        adjacent = summary["adjacent_mbps"]
        for index, speed in enumerate(SPEEDS):
            lines.append(
                f"| {contrast} | {speed} | {summary['reference_mbps'][index]:.2f} | "
                f"{summary['treatment_mbps'][index]:.2f} | "
                f"{summary['gain_mbps'][index]:+.2f} "
                f"[{summary['gain_ci95'][index][0]:+.2f}, {summary['gain_ci95'][index][1]:+.2f}] | "
                f"{summary['gain_percent'][index]:+.2f} "
                f"[{summary['gain_percent_ci95'][index][0]:+.2f}, "
                f"{summary['gain_percent_ci95'][index][1]:+.2f}] | "
                f"{('—' if index + 1 >= len(SPEEDS) else ('up' if adjacent[index] > 0 else 'down' if adjacent[index] < 0 else 'flat'))} | "
                f"{summary['slope']:+.2f} [{summary['slope_ci95'][0]:+.2f}, {summary['slope_ci95'][1]:+.2f}] |")
    lines.extend([
        "", "## TF 变化减 MLP 变化的交互", "",
        "定义：`(candidate TF − sampling TF) − (candidate MLP − sampling MLP)`；"
        "正值表示候选 TF 相对采样分支的提升大于 MLP 的提升。", "",
        "| 速度 | 交互均值 Mbps | 95% CI |", "|---:|---:|---|",
    ])
    for speed in SPEEDS:
        item = interaction["by_speed"][str(speed)]
        lines.append(f"| {speed} | {item['mean_mbps']:+.2f} | "
                     f"[{item['ci95'][0]:+.2f}, {item['ci95'][1]:+.2f}] |")
    lines.append("")
    (out / "report.md").write_text("\n".join(lines), encoding="utf8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    experiments = parser.add_mutually_exclusive_group()
    experiments.add_argument("--split-credit", action="store_true",
                             help="candidate uses split_credit=true and greedy_credit=false")
    experiments.add_argument("--power-context", action="store_true",
                             help="candidate uses power_context=true, split_credit=false, greedy_credit=false")
    args = parser.parse_args(argv)
    try:
        run = args.run.resolve()
        out = args.out.resolve()
        candidate_dir = run
        require(candidate_dir.is_dir(), f"candidate run directory not found: {run}")
        candidate_paired = read_json(candidate_dir / "paired.json")
        candidate_registration = read_json(candidate_dir / "registration.json")
        sampling_registration = read_json(SAMPLING_DIR / "registration.json")
        credit_mode = validate_credit_mode(candidate_registration, args.split_credit,
                                           args.power_context)
        require(not sampling_registration.get("greedy_credit")
                and not sampling_registration.get("split_credit")
                and not sampling_registration.get("power_context"),
                "expected non-greedy, non-split, non-power sampled behavior for reference")
        validate_architecture(candidate_registration, sampling_registration, credit_mode)
        budget = validate_registration(candidate_registration, sampling_registration)
        candidate_rows = read_csv(candidate_dir / "scenes.csv", SCENE_FIELDS, "candidate")
        sampling_rows = read_csv(SAMPLING_DIR / "scenes.csv", SCENE_FIELDS, "sampling")
        initial_rows = read_csv(INITIAL_SCENES, INITIAL_FIELDS, "initial")
        candidate = validate_scenes(candidate_rows, "candidate")
        sampling = validate_scenes(sampling_rows, "sampling")
        initial = validate_initial(initial_rows)
        paper_cells = load_paper_cells()
        panels = build_all_panels(candidate, sampling, initial, paper_cells)
        pairs = {
            "candidate_tf_vs_sampling_tf": (panels["candidate_tf"], panels["sampling_tf"]),
            "candidate_mlp_vs_sampling_mlp": (panels["candidate_mlp"], panels["sampling_mlp"]),
            "candidate_tf_vs_candidate_mlp": (panels["candidate_tf"], panels["candidate_mlp"]),
            "candidate_tf_vs_initial_tf": (panels["candidate_tf"], panels["initial_tf"]),
            "candidate_tf_vs_paper_mappo": (panels["candidate_tf"], panels["paper"]),
        }
        summaries = {name: compute(treatment, reference)[0] for name, (treatment, reference) in pairs.items()}
        verification = verify_candidate_paired(candidate_paired, summaries)
        interaction = interaction_summary(rates_by_speed(candidate, sampling, initial))
        write_outputs(out, summaries, interaction, verification, budget, candidate_paired,
                      credit_mode)
        print(f"wrote {out}")
        return 0
    except ReportError as error:
        print(f"[greedy-credit] ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
