#!/usr/bin/env python
"""Attribution audit over completed paper-mobile development panels.

The script reads only the completed development panels named in
``analysis_outputs/paper_mobile`` and writes the resulting attribution tables to the project output directory. It builds a
chain of matched paired contrasts, verifies the radio configuration, source
hashes and scene digests, reuses ``scripts.report_paper_pairs.compute`` for
every valid pair, and marks any contrast that changes several factors at once
or crosses a source version as unknown/not attributable.

Each valid pair contains 4 speeds x 2 training seeds x 8 scenes = 64 paired
scene means. A scene mean aggregates 200 decision steps; no time step is
treated as an independent pair, so there are no pseudo-replicates.

Run:
    python scripts/audit_actor_attribution.py
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_paper_pairs import compute  # noqa: E402

BASE = ROOT / "analysis_outputs" / "paper_mobile"
HERE = BASE / "actor_attribution_v1"
SHARING = BASE / "sharing_dev_9600_3b4f16f8d4f7_cpu_numpy"
TEAM = BASE / "team_dev_9600_1dd164f7f44b"
ONE_STEP = BASE / "one_step_dev_9600_45c83a00c8d9"
CREDIT = BASE / "history_ablation_build" / "src" / "analysis_outputs" / "paper_mobile" / "credit_551532706a_f4"

SPEEDS = (0, 5, 15, 30)
SEEDS = (137, 251)
SCENARIOS = list(range(90500, 90508))
EXPECTED_PAIRS = len(SPEEDS) * len(SEEDS) * len(SCENARIOS)
RUN_SPECIFIC = {"experiment_name", "seed", "ue_speed", "policy_device_resolved",
                "run_dir", "config_source_run_dir"}
ABS_PATH = re.compile(r"(?i)(?:^|[\s\"'=(,\[])(?:[a-z]:[\\/]|\\\\[^\\\s]+|/(?:home|users|mnt|tmp|opt|data|workspace|root)(?:/|$))")


class AuditError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def clean(value):
    """Remove machine-specific absolute path spellings from exported configs."""
    if isinstance(value, str):
        path = Path(value)
        if path.is_absolute():
            return path.name
    return value


def stage_sources(stage: dict) -> dict[str, str]:
    if stage["source_group"] == "sharing":
        return read_json(SHARING / "sources.json")
    registration = {
        "team": TEAM / "registration.json",
        "onestep": ONE_STEP / "registration.json",
        "credit": CREDIT / "registration.json",
    }[stage["source_group"]]
    return read_json(registration)["sources"]


def load_stage(stage: dict) -> dict:
    panel = stage["panel"]
    cells = {}
    for speed in SPEEDS:
        for seed in SEEDS:
            path = panel / f"v{speed}" / f"{stage['actor']}_s{seed}" / "evaluation.json"
            require(path.is_file(), f"{stage['id']}: missing {path.relative_to(BASE).as_posix()}")
            evaluation = read_json(path)
            config = evaluation.get("config") or {}
            require(int(config.get("num_env_steps", -1)) == 9600,
                    f"{stage['id']}: expected 9600-step run for v{speed} s{seed}")
            require(config.get("paper_actor") == stage["actor"],
                    f"{stage['id']}: paper_actor mismatch for v{speed} s{seed}")
            require(float(config.get("ue_speed", -1)) == float(speed),
                    f"{stage['id']}: speed mismatch for v{speed} s{seed}")
            require(int(config.get("seed", -1)) == seed,
                    f"{stage['id']}: seed mismatch for v{speed} s{seed}")
            require(int(config.get("paper_share_actor", -1)) == stage["paper_share_actor"],
                    f"{stage['id']}: expected paper_share_actor={stage['paper_share_actor']}")
            require(config.get("reward_mode") == stage["reward_mode"],
                    f"{stage['id']}: expected reward_mode={stage['reward_mode']}")
            require(abs(float(config.get("gamma")) - stage["gamma"]) <= 1e-12,
                    f"{stage['id']}: expected gamma={stage['gamma']}")
            require(evaluation.get("evaluation_phase") == "validation",
                    f"{stage['id']}: expected the development/validation phase")
            require(evaluation.get("evaluation_seeds") == SCENARIOS,
                    f"{stage['id']}: expected scenarios 90500-90507")
            require(float(evaluation.get("objective_seconds", -1)) == 100.0,
                    f"{stage['id']}: expected 100-second episodes")
            require(int(evaluation.get("horizon", -1)) == 200,
                    f"{stage['id']}: expected 200 decision steps")
            scenarios = evaluation.get("scenarios")
            require(isinstance(scenarios, list) and len(scenarios) == len(SCENARIOS),
                    f"{stage['id']}: expected eight scenarios")
            require([scene["scenario_seed"] for scene in scenarios] == SCENARIOS,
                    f"{stage['id']}: scenario order mismatch")
            mean = sum(float(scene["sum_rate_mbps"]) for scene in scenarios) / len(scenarios)
            require(abs(mean - float(evaluation["sum_rate_mbps"])) <= 1e-6,
                    f"{stage['id']}: stored mean mismatch for v{speed} s{seed}")
            cells[(speed, seed)] = evaluation
    require(len(cells) == len(SPEEDS) * len(SEEDS), f"{stage['id']}: incomplete cell grid")
    return {"stage": stage, "cells": cells, "sources": stage_sources(stage)}


def config_diff(left: dict, right: dict) -> dict:
    c1, c2 = left["config"], right["config"]
    keys = sorted((set(c1) | set(c2)) - RUN_SPECIFIC)
    return {key: (clean(c1.get(key)), clean(c2.get(key)))
            for key in keys if c1.get(key) != c2.get(key)}


def consistent_diff(left: dict, right: dict) -> dict:
    diffs = [config_diff(left["cells"][key], right["cells"][key])
             for key in sorted(left["cells"])]
    serialized = {json.dumps(diff, sort_keys=True, ensure_ascii=False) for diff in diffs}
    require(len(serialized) == 1,
            f"{left['stage']['id']} -> {right['stage']['id']}: config difference varies across cells")
    return diffs[0]


def source_relation(left: dict, right: dict) -> dict:
    a, b = left["sources"], right["sources"]
    common = set(a) & set(b)
    changed = sorted(name for name in common if a[name] != b[name])
    extra_left = sorted(set(a) - set(b))
    extra_right = sorted(set(b) - set(a))
    return {
        "left_group": left["stage"]["source_group"],
        "right_group": right["stage"]["source_group"],
        "common_files": len(common),
        "changed_common_files": changed,
        "only_left": extra_left,
        "only_right": extra_right,
        "same_core": not changed,
    }


def digest_audit(stages: list[dict]) -> dict:
    reference = {}
    for stage in stages:
        for key, evaluation in stage["cells"].items():
            digests = tuple(scene["initial_state_digest"] for scene in evaluation["scenarios"])
            if key not in reference:
                reference[key] = (stage["stage"]["id"], digests)
            else:
                require(digests == reference[key][1],
                        f"digest mismatch for {key}: {stage['stage']['id']} vs {reference[key][0]}")
    scenes = sum(len(evaluation["scenarios"]) for evaluation in stages[0]["cells"].values())
    return {"cells_checked": len(reference), "scene_digests_checked": scenes,
            "identical": True}


def pair_record(step: dict, left: dict, right: dict) -> dict:
    summary, rows = compute(right["cells"], left["cells"])
    for i, speed in enumerate(SPEEDS):
        for label, stage in (("reference_mbps", left), ("treatment_mbps", right)):
            direct = sum(stage["cells"][speed, seed]["sum_rate_mbps"] for seed in SEEDS) / len(SEEDS)
            require(math.isclose(summary[label][i], direct, abs_tol=1e-8),
                    f"{step['id']}: mislabeled {label} at {speed} m/s")
    require(summary["phase"] == "validation"
            and summary["scenario_seeds"] == SCENARIOS
            and summary["training_seeds"] == list(SEEDS)
            and list(summary["speeds"]) == list(SPEEDS),
            f"{step['id']}: unexpected paired panel metadata")
    keys = [(row["speed"], row["train_seed"], row["scenario"]) for row in rows]
    expected = {(speed, seed, scenario) for speed in SPEEDS for seed in SEEDS for scenario in SCENARIOS}
    require(len(rows) == EXPECTED_PAIRS and len(set(keys)) == EXPECTED_PAIRS and set(keys) == expected,
            f"{step['id']}: expected 64 unique scene pairs, got {len(rows)} with {len(set(keys))} unique")
    per_cell = {}
    for row in rows:
        per_cell.setdefault((row["speed"], row["train_seed"]), set()).add(row["scenario"])
    require(all(scenes == set(SCENARIOS) for scenes in per_cell.values()),
            f"{step['id']}: incomplete scenarios in a paired cell")
    return {
        "summary": summary,
        "pairs": len(rows),
        "unique_pairs": len(set(keys)),
        "pseudo_time_step_replicas": False,
        "pairing_unit": "scene mean over 200 decision steps",
        "scenarios_per_cell": len(SCENARIOS),
    }


STAGES = {
    "independent_original": dict(
        id="independent_original", label="独立原论文 MLP", panel=SHARING / "sharing_dev_9600_3b4f16f8d4f7_cpu_numpy_reference",
        actor="original", paper_share_actor=0, reward_mode="paper", gamma=0.99, source_group="sharing"),
    "shared_mlp_paper": dict(
        id="shared_mlp_paper", label="共享 MLP（论文奖励, γ=0.99）", panel=SHARING / "sharing_dev_9600_3b4f16f8d4f7_cpu_numpy_shared_mlp",
        actor="original", paper_share_actor=1, reward_mode="paper", gamma=0.99, source_group="sharing"),
    "shared_mlp_team099": dict(
        id="shared_mlp_team099", label="共享 MLP（team 奖励, γ=0.99）", panel=TEAM,
        actor="original", paper_share_actor=1, reward_mode="team_rate", gamma=0.99, source_group="team"),
    "shared_mlp_team0": dict(
        id="shared_mlp_team0", label="共享 MLP（team 奖励, γ=0）", panel=ONE_STEP,
        actor="original", paper_share_actor=1, reward_mode="team_rate", gamma=0.0, source_group="onestep"),
    "shared_tf_team0": dict(
        id="shared_tf_team0", label="共享时空 Transformer（team, γ=0）", panel=ONE_STEP,
        actor="transformer", paper_share_actor=1, reward_mode="team_rate", gamma=0.0, source_group="onestep"),
    "credit_track_mlp0": dict(
        id="credit_track_mlp0", label="匹配 MLP（credit, peer=0）", panel=CREDIT / "credit_551532706a_f4_p0",
        actor="track_mlp", paper_share_actor=1, reward_mode="team_rate", gamma=0.0, source_group="credit"),
    "credit_tf0": dict(
        id="credit_tf0", label="匹配时空 Transformer（credit, peer=0）", panel=CREDIT / "credit_551532706a_f4_p0",
        actor="transformer", paper_share_actor=1, reward_mode="team_rate", gamma=0.0, source_group="credit"),
}

STEPS = [
    dict(id="s1_independent_to_shared", reference="independent_original", treatment="shared_mlp_paper",
         intended={"paper_share_actor"}, label="独立 → 共享 Actor（论文奖励）"),
    dict(id="s2_paper_to_team_reward", reference="shared_mlp_paper", treatment="shared_mlp_team099",
         intended={"reward_mode"}, label="论文奖励 → team 奖励（γ=0.99 不变）"),
    dict(id="s3_discount_099_to_0", reference="shared_mlp_team099", treatment="shared_mlp_team0",
         intended={"gamma"}, label="折扣 γ=0.99 → 0（team 奖励不变）"),
    dict(id="s4_shared_mlp_to_shared_tf", reference="shared_mlp_team0", treatment="shared_tf_team0",
         intended={"paper_actor"}, label="共享 MLP → 共享时空 Transformer（同 team/γ=0/四帧观测）"),
    dict(id="s5_matched_mlp_to_tf_credit", reference="credit_track_mlp0", treatment="credit_tf0",
         intended={"paper_actor"}, label="匹配 MLP → 匹配时空 Transformer（credit 源, peer=0）"),
]

UNKNOWN_LINKS = [
    dict(id="x1_onestep_tf_to_credit_tf", reference="shared_tf_team0", treatment="credit_tf0",
         reason="源版本不同：credit 的 paper_actor/PPO/runner 等 7 个核心文件哈希与 one_step 不同；"
                "且 peer baseline 由无改为 0。无法把差异归因给任一单因素。"),
    dict(id="x2_onestep_mlp_to_credit_mlp", reference="shared_mlp_team0", treatment="credit_track_mlp0",
         reason="同时改变 Actor 类型（original→track_mlp）、训练源版本（credit 7 个核心文件不同）"
                "与 peer baseline（无→0），未知。"),
]

COMBINED_LINKS = [
    dict(id="x3_reward_and_discount_together", reference="shared_mlp_paper", treatment="shared_mlp_team0",
         reason="reward_mode 与 gamma 同时改变；主链已拆成 s2、s3 两步，本组合不参与逐因素归因。"),
]


def main() -> int:
    HERE.mkdir(parents=True, exist_ok=True)
    stages = {key: load_stage(value) for key, value in STAGES.items()}
    digests = digest_audit(list(stages.values()))

    step_records, csv_rows = [], []
    for step in STEPS:
        left, right = stages[step["reference"]], stages[step["treatment"]]
        observed = consistent_diff(left, right)
        source = source_relation(left, right)
        pair = pair_record(step, left, right)
        unintended = sorted(set(observed) - step["intended"])
        if not source["same_core"]:
            status = "source_mismatch_unknown"
        elif unintended:
            status = "multivariate"
        else:
            status = "single_factor"
        chainable = status != "source_mismatch_unknown" and "credit" not in (
            left["stage"]["source_group"], right["stage"]["source_group"])
        record = {
            "id": step["id"], "label": step["label"],
            "reference": left["stage"]["id"], "treatment": right["stage"]["id"],
            "intended_factor_keys": sorted(step["intended"]),
            "observed_config_diff": observed,
            "unintended_factor_keys": unintended,
            "attribution_status": status,
            "chainable": chainable,
            "source": source,
            "digests": {"cells": digests["cells_checked"], "scenes": digests["scene_digests_checked"],
                        "identical": digests["identical"]},
            "pairing": pair,
        }
        step_records.append(record)
        summary = pair["summary"]
        for index, speed in enumerate(SPEEDS):
            gain_ci = summary["gain_ci95"][index]
            percent_ci = summary["gain_percent_ci95"][index]
            csv_rows.append({
                "step": step["id"], "reference": left["stage"]["id"], "treatment": right["stage"]["id"],
                "status": status, "chainable": str(chainable).lower(),
                "factor_keys": ",".join(sorted(observed)),
                "unintended_factor_keys": ",".join(unintended),
                "source_same_core": str(source["same_core"]).lower(),
                "pairs": pair["pairs"],
                "speed": speed,
                "reference_mbps": f"{float(summary['reference_mbps'][index]):.6f}",
                "treatment_mbps": f"{float(summary['treatment_mbps'][index]):.6f}",
                "absolute_gain_mbps": f"{float(summary['gain_mbps'][index]):+.6f}",
                "gain_ci95_low_mbps": f"{float(gain_ci[0]):+.6f}",
                "gain_ci95_high_mbps": f"{float(gain_ci[1]):+.6f}",
                "relative_gain_percent": f"{float(summary['gain_percent'][index]):+.6f}",
                "relative_ci95_low_percent": f"{float(percent_ci[0]):+.6f}",
                "relative_ci95_high_percent": f"{float(percent_ci[1]):+.6f}",
            })

    unknown = []
    for link in UNKNOWN_LINKS:
        left, right = stages[link["reference"]], stages[link["treatment"]]
        unknown.append({
            "id": link["id"], "reason": link["reason"],
            "reference": left["stage"]["id"], "treatment": right["stage"]["id"],
            "observed_config_diff": consistent_diff(left, right),
            "source": source_relation(left, right),
            "attribution_status": "unknown",
            "statistics": None,
            "explanation": "不提供该跨版本的逐速度差值，避免把源版本、Actor 实现和 peer baseline 混合后硬性分摊。",
        })
    combined = []
    for link in COMBINED_LINKS:
        left, right = stages[link["reference"]], stages[link["treatment"]]
        combined.append({
            "id": link["id"], "reason": link["reason"],
            "reference": left["stage"]["id"], "treatment": right["stage"]["id"],
            "observed_config_diff": consistent_diff(left, right),
            "source": source_relation(left, right),
            "attribution_status": "combined_not_attributed",
            "statistics": None,
            "explanation": "组合切换只在主链中用 s2、s3 分别隔离；这里不拆分该组合的差值。",
        })

    write_csv(HERE / "steps.csv", csv_rows)
    (HERE / "explanation.md").write_text(render_explanation(step_records, unknown, combined, digests), encoding="utf8")
    for path in HERE.iterdir():
        if path.suffix in (".json", ".csv", ".md"):
            require(ABS_PATH.search(path.read_text(encoding="utf8")) is None,
                    f"machine path leaked into {path.name}")
    print(f"wrote {len(step_records)} valid steps, {len(unknown)} unknown links to {HERE}")
    return 0


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def delta_cell(summary: dict, index: int) -> str:
    gain = float(summary["gain_mbps"][index])
    low, high = summary["gain_ci95"][index]
    return f"{gain:+.2f} [{float(low):+.2f}, {float(high):+.2f}]"


def render_explanation(steps: list[dict], unknown: list[dict], combined: list[dict],
                       digests: dict) -> str:
    lines = [
        "# Teacher / Actor 归因核算（开发集）", "",
        "只读已完成开发面板：90500–90507，4 速度 × 训练种子 137/251（面板实际为 137/251，没有 136）× 9600 步；"
        "所有有效对照均为 64 个场景配对（4×2×8），每个场景先对 200 步求均值，"
        "没有把时间步当独立重复。", "",
        "## 固定面板", "",
        "| 阶段 | Actor | 共享 | 奖励 | γ | 源版本组 |",
        "|---|---|---:|---|---:|---|",
    ]
    for stage in STAGES.values():
        lines.append(f"| {stage['label']} | {stage['actor']} | {stage['paper_share_actor']} "
                     f"| {stage['reward_mode']} | {stage['gamma']:.2f} | {stage['source_group']} |")
    lines.extend(["", f"场景核对：{digests['cells_checked']} 个速度×种子 cell、"
                      f"{digests['scene_digests_checked']} 个 scene digest 在不同阶段完全一致。", "",
                  "## 可计算的有效配对步骤", "",
                  "| 步骤 | 设计因素 | 状态 | 0 m/s Δ Mbps [95% CI] | 5 m/s | 15 m/s | 30 m/s |",
                  "|---|---|---|---|---|---|---|"])
    for step in steps:
        summary = step["pairing"]["summary"]
        cells = " | ".join(delta_cell(summary, index) for index in range(len(SPEEDS)))
        factors = ", ".join(f"{key}" for key in step["observed_config_diff"])
        lines.append(f"| {step['label']} | {factors} | {step['attribution_status']} | {cells} |")
    lines.extend(["", "## 逐步骤说明", ""])
    for step in steps:
        observed = "\n".join(f"  - `{key}`: {value[0]!r} → {value[1]!r}"
                             for key, value in step["observed_config_diff"].items())
        extras = [f"{key}={value!r}" for key, value in step["observed_config_diff"].items()
                  if key not in step["intended_factor_keys"]]
        source_extra = ""
        if step["source"]["only_left"] or step["source"]["only_right"]:
            source_extra = ("；驱动脚本不同（仅训练入口脚本）："
                            f"{step['source']['only_left']} vs {step['source']['only_right']}")
        lines.extend([
            f"### {step['label']}", "",
            f"状态：`{step['attribution_status']}`；可接在主链后：{'是' if step['chainable'] else '否'}。",
            f"实际观察到的配置差异：", observed or "  - 无",
            f"非设计因素：{', '.join(extras) if extras else '无'}。",
            f"源版本：{step['source']['common_files']} 个共同文件，"
            f"{'核心文件完全一致' if step['source']['same_core'] else '核心文件不同'}{source_extra}。",
            f"配对场景数：{step['pairing']['pairs']}（唯一 {step['pairing']['unique_pairs']}，"
            f"伪时间步重复：否）。", "",
        ])
    lines.extend(["", "## 未知/不可隔离的对照", ""])
    for item in unknown:
        details = ", ".join(f"`{key}`: {value[0]!r}→{value[1]!r}"
                            for key, value in item["observed_config_diff"].items())
        lines.append(
            f"- **{item['id']}**：{item['reason']} 观察到的差异：{details or '无'}；"
            f"源版本不同文件 {len(item['source']['changed_common_files'])} 个。"
            "（不给出差值，记为未知）")
    lines.extend(["", "## 组合切换（已用相邻两步隔离，不在此拆分）", ""])
    for item in combined:
        details = ", ".join(f"`{key}`: {value[0]!r}→{value[1]!r}"
                            for key, value in item["observed_config_diff"].items())
        lines.append(f"- **{item['id']}**：{item['reason']} 观察到的差异：{details}。")
    lines.extend([
        "", "## 方法", "",
        "- 每个有效对照直接调用 `scripts/report_paper_pairs.compute`；其环境协议一致性校验"
        "（reward_mode 除外）、9600 步预算、100 秒/200 步与场景顺序校验均通过。",
        "- 每个有效对照断言 64 个唯一 (速度, 训练种子, 场景) 配对；场景先对 200 步求均值，"
        "时间步不作为独立样本。",
        "- 配置差异、源哈希、scene digest 逐对检查；多项同时改变或跨源版本时只列差异、不拆分成单因素。",
        "", "## 解释边界", "",
        "- s1 同时改动了 `paper_share_actor` 和 `paper_update_backend`（auto→batched）；"
        "表中该步的差值只能归因于这两个变化的组合，禁止再拆成“共享 Actor 单独贡献”。",
        "- s2、s3 分别只改奖励与折扣；两者可相减但不能把其他组合差值硬分摊。"
        "奖励+折扣的组合（x3）不在主链中使用。",
        "- s4 是同一 one_step 源、同一 team/γ=0/四帧观测配置下的 Actor 变化；"
        "它对比的 MLP 是 shared original MLP，不是 credit 的匹配 MLP。",
        "- s5 是 credit 源内部的匹配 MLP→时空 TF 对照，虽然源版本内部干净，"
        "但 credit 与主链的 7 个核心源文件不同，不能把它接在 s4 后当同一条链。",
        "- 跨 s4→s5（或 one_step→credit）的差值为未知：源版本、Actor 实现和 peer baseline 同时变化，"
        "本报告不给该差值，也不做任何按比例分摊。",
        "- 跨面板的 72 个核心源文件哈希一致，仅各自的 run_paper_*.py 驱动脚本不同；credit 源有 7 个核心文件不同。",
        "- one_step_vs_paper_reference 只作为已有跨阶段总差的核对背景，不当作单因素配对：它混合了共享、奖励/折扣与 Actor 变化。",
        "- 上述区间是开发集、2 个训练种子与 8 个场景下的配对推断；区间只描述这些场景上的不确定性，"
        "不能外推到正式测试或训练分布之外。", "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
