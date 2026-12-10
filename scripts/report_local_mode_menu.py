#!/usr/bin/env python
"""Closed-loop development report for the local-mode single/paired diagnostics.

Inputs are the completed development scene files:

    reports/paper-mobile/development/local-mode-single/scenes.csv
    reports/paper-mobile/development/local-mode-paired/scenes.csv

Each must contain 128 unique records: 4 speeds x 2 training seeds x 2 actors x
8 development scenes.  Digests are checked against the sequential-decoder
``sequential=1`` panel and the published ``paper-validation-reference.json``.
The report compares the two local-menu modes and their actors with the existing
paired-rate estimator in ``scripts/report_paper_pairs.py``.

Outputs, written only to ``local-mode-paired``:
    report.md, summary.json

No blind-test access, training, or experiment startup.  Run from the repository
root after data collection is complete:

    .\.venv\Scripts\python.exe .\scripts\report_local_mode_menu.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from scripts.report_paper_pairs import compute  # noqa: E402

BASE = ROOT / "reports" / "paper-mobile" / "development"
SINGLE_DIR = BASE / "local-mode-single"
PAIRED_DIR = BASE / "local-mode-paired"
SEQUENTIAL = BASE / "sequential-decoder" / "scenes.csv"
PAPER_REFERENCE = BASE / "paper-validation-reference.json"
SPEEDS = (0, 5, 15, 30)
SEEDS = (137, 251)
SCENES = tuple(range(90500, 90508))
ACTORS = ("transformer", "track_mlp")
LOCAL_FIELDS = ("speed", "train_seed", "actor", "scenario", "digest", "rate_mbps",
                "nonanchor_decisions", "changed_slots", "mean_query_ms", "max_query_ms",
                "queries_over_slot")
ORIGINAL_FIELDS = ("speed", "actor", "train_seed", "scenario", "sequential", "digest",
                   "rate_mbps", "nonanchor_decisions")
CONTRASTS = (
    ("paired_tf_vs_single_tf", "paired TF vs single TF", "paired TF", "single TF"),
    ("paired_mlp_vs_single_mlp", "paired MLP vs single MLP", "paired MLP", "single MLP"),
    ("single_tf_vs_single_mlp", "single TF vs single MLP", "single TF", "single MLP"),
    ("paired_tf_vs_paired_mlp", "paired TF vs paired MLP", "paired TF", "paired MLP"),
    ("single_tf_vs_paper", "single TF vs paper", "single TF", "paper MAPPO"),
    ("paired_tf_vs_paper", "paired TF vs paper", "paired TF", "paper MAPPO"),
    ("single_tf_vs_original_tf", "single TF vs original TF", "single TF", "original TF"),
    ("single_mlp_vs_original_mlp", "single MLP vs original MLP", "single MLP", "original MLP"),
    ("paired_tf_vs_original_tf", "paired TF vs original TF", "paired TF", "original TF"),
    ("paired_mlp_vs_original_mlp", "paired MLP vs original MLP", "paired MLP", "original MLP"),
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
                f"{label}: unexpected fields")
        rows = list(reader)
    return rows


def finite(value, label: str, nonnegative: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ReportError(f"{label}: malformed number {value!r}") from error
    require(math.isfinite(number), f"{label}: number must be finite")
    if nonnegative:
        require(number >= 0.0, f"{label}: number must be non-negative")
    return number


def validate_registration(directory: Path, focal_users: int) -> dict:
    path = directory / "registration.json"
    require(path.is_file(), f"missing registration: {path}")
    registration = read_json(path)
    require(set(registration["speeds"]) == set(SPEEDS), f"{directory.name}: wrong speeds")
    require(tuple(registration["seeds"]) == SEEDS, f"{directory.name}: wrong seeds")
    require(tuple(registration["scenarios"]) == SCENES, f"{directory.name}: wrong scenes")
    require(int(registration["steps"]) == 200, f"{directory.name}: steps must be 200")
    require(float(registration["objective_seconds"]) == 100.0,
            f"{directory.name}: objective_seconds must be 100")
    require(tuple(registration["query_steps"]) == tuple(range(9, 200, 10)),
            f"{directory.name}: expected 20 query steps")
    require(int(registration["focal_users"]) == focal_users,
            f"{directory.name}: focal_users must be {focal_users}")
    require(int(registration["profiles_per_query"]) == 9,
            f"{directory.name}: profiles_per_query must be 9")
    require(int(registration["synthetic_draws_per_profile"]) == 32,
            f"{directory.name}: synthetic_draws_per_profile must be 32")
    require(registration.get("model") == "frozen initial sequential decoder",
            f"{directory.name}: unexpected model")
    return registration


def load_paper() -> tuple[list, dict]:
    require(PAPER_REFERENCE.is_file(), "published paper-validation-reference.json is missing")
    entries = read_json(PAPER_REFERENCE)
    require(isinstance(entries, list) and len(entries) == 8,
            "paper reference must contain eight speed/seed entries")
    by_key = {}
    for entry in entries:
        config = entry.get("config") or {}
        speed = int(config.get("ue_speed", -1))
        seed = int(config.get("seed", -1))
        require(speed in SPEEDS and seed in SEEDS, "paper reference speed/seed invalid")
        require(entry.get("evaluation_phase") == "validation"
                and entry.get("evaluation_seeds") == list(SCENES)
                and int(entry.get("horizon", -1)) == 200
                and float(entry.get("objective_seconds", -1)) == 100.0,
                "paper reference is not a 200-step validation panel")
        by_key[speed, seed] = entry
    require(set(by_key) == {(speed, seed) for speed in SPEEDS for seed in SEEDS},
            "paper reference does not cover all speeds/seeds")
    return entries, by_key


def load_original() -> dict:
    rows = read_csv(SEQUENTIAL, ORIGINAL_FIELDS, "sequential-decoder")
    selected = [row for row in rows if row["sequential"] == "1"]
    require(len(selected) == 128, "sequential=1 must provide 128 actor/scene records")
    expected = {(speed, seed, actor, scene)
                for speed in SPEEDS for seed in SEEDS for actor in ACTORS for scene in SCENES}
    output = {}
    digests = {}
    for index, row in enumerate(selected, start=2):
        speed = int(row["speed"])
        seed = int(row["train_seed"])
        scene = int(row["scenario"])
        actor = row["actor"]
        key = (speed, seed, actor, scene)
        require(key in expected and key not in output,
                f"sequential row {index}: unexpected or duplicate key")
        require(len(row["digest"]) == 64, f"sequential row {index}: malformed digest")
        output[key] = parse_row_rate(row, f"sequential row {index}")
        digest_key = (speed, seed, scene)
        digest = row["digest"]
        if digest_key in digests:
            require(digests[digest_key] == digest,
                    f"sequential actors disagree on digest {digest_key}")
        digests[digest_key] = digest
    require(set(output) == expected, "sequential=1 incomplete grid")
    return {"rates": output, "digests": digests}


def parse_row_rate(row: dict, label: str) -> float:
    return finite(row["rate_mbps"], f"{label}: rate", nonnegative=True)


def validate_local(directory: Path, label: str, focal_users: int,
                   original: dict, paper_by_key: dict) -> tuple[dict, list[dict], dict]:
    registration = validate_registration(directory, focal_users)
    rows = read_csv(directory / "scenes.csv", LOCAL_FIELDS, label)
    require(len(rows) == 128, f"{label}: expected 128 unique scene records")
    expected = {(speed, seed, actor, scene)
                for speed in SPEEDS for seed in SEEDS for actor in ACTORS for scene in SCENES}
    seen = {}
    for index, row in enumerate(rows, start=2):
        speed = int(row["speed"])
        seed = int(row["train_seed"])
        scene = int(row["scenario"])
        actor = row["actor"]
        key = (speed, seed, actor, scene)
        require(actor in ACTORS and speed in SPEEDS and seed in SEEDS and scene in SCENES,
                f"{label} row {index}: value outside the development grid")
        require(key not in seen, f"{label}: duplicate scene record {key}")
        digest = row["digest"]
        require(len(digest) == 64, f"{label} row {index}: malformed digest")
        require(digest == original["digests"][(speed, seed, scene)],
                f"{label} row {index}: digest differs from sequential=1")
        paper_cell = paper_by_key.get((speed, seed))
        require(paper_cell is not None, f"{label} row {index}: missing paper reference")
        paper_digest = next((s["initial_state_digest"] for s in paper_cell["scenarios"]
                             if int(s["scenario_seed"]) == scene), None)
        require(paper_digest == digest,
                f"{label} row {index}: digest differs from paper reference")
        mean_ms = finite(row["mean_query_ms"], f"{label} row {index}: mean_query_ms",
                         nonnegative=True)
        max_ms = finite(row["max_query_ms"], f"{label} row {index}: max_query_ms",
                        nonnegative=True)
        require(max_ms + 1e-9 >= mean_ms, f"{label} row {index}: max query below mean")
        over = int(row["queries_over_slot"])
        require(over >= 0, f"{label} row {index}: queries_over_slot must be non-negative")
        seen[key] = {
            "rate": parse_row_rate(row, f"{label} row {index}"),
            "digest": digest,
            "mean_query_ms": mean_ms,
            "max_query_ms": max_ms,
            "queries_over_slot": over,
            "changed_slots": int(row["changed_slots"]),
            "nonanchor_decisions": int(row["nonanchor_decisions"]),
        }
    require(set(seen) == expected, f"{label}: incomplete 128-scene grid")
    return seen, rows, registration


def cell_for(template: dict, rates: dict, label: str) -> dict:
    scenarios = []
    for source in template["scenarios"]:
        scene = int(source["scenario_seed"])
        require(scene in rates, f"{label}: missing scene {scene}")
        require(rates[scene]["digest"] == source["initial_state_digest"],
                f"{label}: digest mismatch at scene {scene}")
        scenarios.append(source | {"sum_rate_mbps": float(rates[scene]["rate"])})
    cell = dict(template)
    cell["scenarios"] = scenarios
    cell["sum_rate_mbps"] = float(np.mean([s["sum_rate_mbps"] for s in scenarios]))
    return cell


def panels(single: dict, paired: dict, original: dict, paper_by_key: dict) -> dict:
    result = {"single": {}, "paired": {}, "original": {}, "paper": {}}
    for speed in SPEEDS:
        for seed in SEEDS:
            template = paper_by_key[speed, seed]
            for method, source in (("single", single), ("paired", paired)):
                for actor in ACTORS:
                    rates = {scene: source[speed, seed, actor, scene] for scene in SCENES}
                    result[method][speed, seed, actor] = cell_for(
                        template, rates, f"{method} {actor} v{speed} s{seed}")
            for actor in ACTORS:
                rates = {scene: {"rate": original["rates"][speed, seed, actor, scene],
                                  "digest": original["digests"][speed, seed, scene]}
                         for scene in SCENES}
                result["original"][speed, seed, actor] = cell_for(
                    template, rates, f"original {actor} v{speed} s{seed}")
            result["paper"][speed, seed] = template
    return result


def panel_for(panel: dict, actor: str) -> dict:
    return {(speed, seed): panel[speed, seed, actor]
            for speed in SPEEDS for seed in SEEDS}


def select_panel(panel_map: dict, label: str) -> dict:
    method, actor_label = label.split()[0], label.split()[-1]
    if method == "paper":
        return panel_map["paper"]
    actor = {"TF": "transformer", "MLP": "track_mlp"}[actor_label]
    return panel_for(panel_map[method], actor)


def timing_stats(rows: list[dict]) -> dict:
    total_queries = len(rows) * 20
    late = sum(int(row["queries_over_slot"]) for row in rows)
    means = np.array([float(row["mean_query_ms"]) for row in rows])
    maxima = np.array([float(row["max_query_ms"]) for row in rows])
    return {
        "trajectories": len(rows),
        "queries_per_trajectory": 20,
        "total_queries": total_queries,
        "profiles_per_query": 9,
        "synthetic_draws_per_profile": 32,
        "scores_per_query": 9 * 32,
        "scores_per_trajectory": 20 * 9 * 32,
        "total_profile_draw_scores": total_queries * 9 * 32,
        "mean_query_ms": float(means.mean()),
        "max_query_ms": float(maxima.max()),
        "queries_over_500ms": int(late),
        "queries_over_500ms_fraction": float(late / total_queries) if total_queries else 0.0,
    }


def write_outputs(single: dict, paired: dict, original: dict, paper_by_key: dict,
                  single_timing: dict, paired_timing: dict, registration: dict,
                  single_rows: list, paired_rows: list) -> None:
    require(PAIRED_DIR.is_dir(), "local-mode-paired directory is missing")
    p = panels(single, paired, original, paper_by_key)
    summaries = {}
    for name, _, treatment_label, reference_label in CONTRASTS:
        treatment = select_panel(p, treatment_label)
        reference = select_panel(p, reference_label)
        summaries[name] = compute(treatment, reference)[0]
    payload = {
        "inputs": {
            "single": str(SINGLE_DIR), "paired": str(PAIRED_DIR),
            "sequential_decoder": str(SEQUENTIAL), "paper_reference": str(PAPER_REFERENCE),
        },
        "registration": registration,
        "validation": {
            "single_records": len(single_rows), "paired_records": len(paired_rows),
            "unique_keys_per_folder": 128, "digests_checked": "sequential=1 and paper-validation-reference",
        },
        "cost": {
            "query_steps": 20, "profiles_per_query": 9, "synthetic_draws_per_profile": 32,
            "scores_per_query": 288, "scores_per_trajectory": 5760,
            "trajectories_per_mode": 128, "total_queries_per_mode": 2560,
            "total_profile_draw_scores_per_mode": 737280,
            "note": "single and paired both score 9 profiles x 32 draws per query; paired changes two UEs per profile, single changes one",
        },
        "timing": {"single": single_timing, "paired": paired_timing},
        "contrasts": summaries,
        "method": {
            "steps_per_trajectory": 200, "objective_seconds": 100,
            "shared_query_steps": list(range(9, 200, 10)),
            "aggregation": "each CSV row is a 200-step scene mean; bootstrap resamples training seeds and scenes, not decision steps",
            "timeout": "queries_over_slot counts >500 ms queries; throughput is computed on logical slots and is not discounted for timeouts",
            "single_menu": "one focal UE; nine actions; other UEs fixed",
            "paired_menu": "focal plus best reciprocal-rank-overlap partner; nine mode/size combinations; other UEs fixed",
        },
    }
    (PAIRED_DIR / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf8")

    lines = [
        "# Local mode single vs paired 闭环开发报告", "",
        "数据：`local-mode-single` 与 `local-mode-paired` 的 128 个唯一场景记录"
        "（4 速度 × 2 训练种子 × 2 Actor × 8 开发场景）。"
        "digest 逐条与 `sequential-decoder` 的 `sequential=1` 以及已发布 "
        "`paper-validation-reference.json` 校验相等。", "",
        "## 计算量与耗时", "",
        "两条轨迹均为 200 步 / 100 秒；每轨 20 个查询点（第 9,19,…,199 步），"
        "每个查询 9 个 profile × 32 次合成信道 = 288 次 profile-draw 评分，"
        "每轨 5,760 次、每模式共 737,280 次；共 2,560 次查询。"
        "single 每个候选只改变一个焦点 UE；paired 同时改变焦点 UE 和 reciprocal-rank-overlap 最高的伙伴 UE，"
        "两者评分调用量相同，但 paired 的联合动作改动范围更大。", "",
        "| 模式 | 轨迹 | 查询 | 平均查询 ms | 最慢查询 ms | >500 ms 查询 | >500 ms 比例 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, timing in (("single", single_timing), ("paired", paired_timing)):
        lines.append(
            f"| {label} | {timing['trajectories']} | {timing['total_queries']} | "
            f"{timing['mean_query_ms']:.2f} | {timing['max_query_ms']:.2f} | "
            f"{timing['queries_over_500ms']} | {100 * timing['queries_over_500ms_fraction']:.2f}% |")
    lines.extend([
        "", "> 吞吐按逻辑时隙计算；超过 500 ms 的查询不计入扣除，"
        "`queries_over_slot` 只记录超时次数，耗时为本机 wall-clock 诊断。", "",
        "## 绝对配对差（Mbps [95% CI]；正值为 treatment 更高）", "",
        "| 对照 | 0 m/s | 5 m/s | 15 m/s | 30 m/s |", "|---|---:|---:|---:|---:|",
    ])
    for name, label, _, _ in CONTRASTS:
        summary = summaries[name]
        cells = []
        for index in range(len(SPEEDS)):
            ci = summary["gain_ci95"][index]
            cells.append(f"{summary['gain_mbps'][index]:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.extend([
        "", "## 相对配对差（% [95% CI]）", "",
        "| 对照 | 0 m/s | 5 m/s | 15 m/s | 30 m/s | 全速斜率 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, label, _, _ in CONTRASTS:
        summary = summaries[name]
        cells = []
        for index in range(len(SPEEDS)):
            ci = summary["gain_percent_ci95"][index]
            cells.append(f"{summary['gain_percent'][index]:+.2f}% [{ci[0]:+.2f}, {ci[1]:+.2f}]")
        lines.append(f"| {label} | " + " | ".join(cells) +
                     f" | {summary['slope']:+.2f} [{summary['slope_ci95'][0]:+.2f}, "
                     f"{summary['slope_ci95'][1]:+.2f}] |")
    lines.extend([
        "", "## 相邻速度差与同时区间", "",
        "相邻差按速度 0→5、5→15、15→30；"
        "括号内为 familywise 同时 95% CI。", "",
        "| 对照 | 0→5 Mbps | 5→15 Mbps | 15→30 Mbps |", "|---|---:|---:|---:|",
    ])
    for name, label, _, _ in CONTRASTS:
        summary = summaries[name]
        cells = []
        for index in range(len(summary["adjacent_mbps"])):
            ci = summary["adjacent_familywise_ci95"][index]
            cells.append(f"{summary['adjacent_mbps'][index]:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.extend([
        "", "## 解释边界", "",
        "- 这是固定的初始 sequential decoder 在 90500–90507 开发场景上的闭环成绩；"
        "每个 CSV 行先按 200 步聚合为场景均值，区间按训练种子×场景配对重抽样，"
        "不以 200 个决策步作为独立重复。",
        "- 仅比较本地菜单的 single/paired 计算方式及其 Actor；开发场景结果不能外推为盲测或最终策略结论。",
        "- 查询耗时是本机 wall-clock 测量；500 ms 超时没有从吞吐中扣除，"
        "paired vs single 的收益与计算开销需分别解读。", "",
        r"复现命令：`.\.venv\Scripts\python.exe .\scripts\report_local_mode_menu.py`", "",
    ])
    (PAIRED_DIR / "report.md").write_text("\n".join(lines), encoding="utf8")


def main() -> int:
    try:
        original = load_original()
        _, paper_by_key = load_paper()
        single, single_rows, single_registration = validate_local(
            SINGLE_DIR, "single", 1, original, paper_by_key)
        paired, paired_rows, paired_registration = validate_local(
            PAIRED_DIR, "paired", 2, original, paper_by_key)
        require(set(single) == set(paired), "single/paired keys differ")
        for key in ("speeds", "seeds", "scenarios", "steps", "objective_seconds",
                    "query_steps", "synthetic_draws_per_profile", "profiles_per_query",
                    "focal_and_draw_rng"):
            require(single_registration.get(key) == paired_registration.get(key),
                    f"single/paired registrations differ on {key}")
        single_timing = timing_stats(single_rows)
        paired_timing = timing_stats(paired_rows)
        write_outputs(single, paired, original, paper_by_key, single_timing, paired_timing,
                      {"single": single_registration, "paired": paired_registration},
                      single_rows, paired_rows)
        print(f"wrote {PAIRED_DIR / 'report.md'}")
        return 0
    except (ReportError, KeyError, ValueError) as error:
        print(f"[local-mode-menu] ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
