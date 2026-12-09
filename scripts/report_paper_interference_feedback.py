#!/usr/bin/env python
"""Pair the completed development feedback experiment against registered baselines.

Input: ``run/scenes.csv`` with the fixed columns
``speed,train_seed,scenario,actor,feedback,rate_mbps,digest``.

The script validates the complete 4 speeds x 2 seeds x 8 scenes x 2 actors x
2 feedback grid, checks every digest against the registered matched-reference
trajectory, and uses ``scripts.report_paper_pairs.compute`` for four paired
contrasts:

* enriched Transformer vs enriched matched MLP;
* enriched Transformer vs ablated Transformer;
* enriched MLP vs ablated MLP;
* enriched Transformer vs paper original.

Only development artifacts are read.  The additional offline channel-feedback
supervision and the common coverage cost are reported as costs; the enriched
versus paper-original contrast is explicitly not treated as a budget-equal
original comparison.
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

from scripts.report_paper_pairs import compute, panel  # noqa: E402
from scripts.audit_actor_attribution import STAGES  # noqa: E402

SPEEDS = (0, 5, 15, 30)
TRAIN_SEEDS = (137, 251)
SCENARIOS = tuple(range(90500, 90508))
ACTORS = ("transformer", "track_mlp")
FEEDBACKS = (0, 1)
FIELDS = ("speed", "train_seed", "scenario", "actor", "feedback", "rate_mbps", "digest")
MATCHED_REFERENCE = (
    ROOT / "analysis_outputs" / "paper_mobile" / "history_ablation_build" / "src" /
    "analysis_outputs" / "paper_mobile" / "credit_551532706a_f4" / "credit_551532706a_f4_p0"
)
EXPECTED_ROWS = len(SPEEDS) * len(TRAIN_SEEDS) * len(SCENARIOS) * len(ACTORS) * len(FEEDBACKS)
CONTRASTS = (
    ("enriched_tf_vs_enriched_mlp", "enriched Transformer", "enriched matched MLP", True,
     "同一 feedback=1 条件下的架构/提议器对照。"),
    ("enriched_tf_vs_ablated_tf", "enriched Transformer", "ablated Transformer", True,
     "同一 Transformer 骨干的 feedback=1 与 feedback=0 对照。"),
    ("enriched_mlp_vs_ablated_mlp", "enriched matched MLP", "ablated matched MLP", True,
     "同一匹配 MLP 骨干的 feedback=1 与 feedback=0 对照。"),
    ("enriched_tf_vs_paper_original", "enriched Transformer", "paper original", False,
     "有额外离线信道监督与共同覆盖成本，不是预算相同的原版论文对照。"),
)


class FeedbackError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise FeedbackError(message)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def read_rows(path: Path) -> list[dict]:
    require(path.is_file(), f"missing input file: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None, "input CSV has no header")
        require(len(reader.fieldnames) == len(FIELDS) and set(reader.fieldnames) == set(FIELDS),
                f"wrong input fields: {reader.fieldnames}")
        rows = list(reader)
    require(len(rows) == EXPECTED_ROWS, f"expected {EXPECTED_ROWS} rows, got {len(rows)}")
    return rows


def validate_rows(rows: list[dict], expected_digests: dict[int, dict[int, dict[int, dict[str, str]]]]):
    """Validate schema, grid, finite rates and the registered scene digests."""
    require(len(rows) == EXPECTED_ROWS, f"expected {EXPECTED_ROWS} rows, got {len(rows)}")
    seen = {}
    validated = {}
    for index, row in enumerate(rows, start=2):
        if set(row) != set(FIELDS):
            raise FeedbackError(f"row {index}: wrong fields {sorted(row)}")
        try:
            speed = int(row["speed"])
            seed = int(row["train_seed"])
            scenario = int(row["scenario"])
            feedback = int(row["feedback"])
            rate = float(row["rate_mbps"])
        except (TypeError, ValueError) as error:
            raise FeedbackError(f"row {index}: malformed numeric field ({error})") from error
        actor = row["actor"]
        require(speed in SPEEDS, f"row {index}: unsupported speed {speed}")
        require(seed in TRAIN_SEEDS, f"row {index}: unsupported training seed {seed}")
        require(scenario in SCENARIOS, f"row {index}: unsupported scenario {scenario}")
        require(actor in ACTORS, f"row {index}: unsupported actor {actor!r}")
        require(feedback in FEEDBACKS, f"row {index}: feedback must be 0 or 1")
        require(math.isfinite(rate) and rate >= 0.0,
                f"row {index}: rate_mbps must be finite and non-negative")
        digest = row["digest"]
        require(isinstance(digest, str) and len(digest) == 64,
                f"row {index}: digest must be a 64-character string")
        expected = expected_digests[actor][speed][seed][scenario]
        require(digest == expected, f"row {index}: digest does not match the registered trajectory")
        key = (actor, feedback, speed, seed, scenario)
        require(key not in seen, f"duplicate cell: {key}")
        seen[key] = True
        validated[key] = {
            "actor": actor, "feedback": feedback, "speed": speed, "train_seed": seed,
            "scenario": scenario, "rate_mbps": rate, "digest": digest,
        }
    expected_keys = {(actor, feedback, speed, seed, scenario)
                     for actor in ACTORS for feedback in FEEDBACKS
                     for speed in SPEEDS for seed in TRAIN_SEEDS for scenario in SCENARIOS}
    missing = expected_keys - set(validated)
    extra = set(validated) - expected_keys
    require(not missing and not extra,
            f"incomplete grid (missing {len(missing)}, extra {len(extra)})")
    return validated


def load_references() -> tuple[dict[int, dict[int, dict[int, dict[str, str]]]], dict, dict]:
    """Load the fixed matched-reference panel and the paper-original panel."""
    matched_cells, expected = {}, {}
    for actor in ACTORS:
        cells = panel(MATCHED_REFERENCE, actor)
        required_keys = {(speed, seed) for speed in SPEEDS for seed in TRAIN_SEEDS}
        require(set(cells) == required_keys,
                f"matched reference panel for {actor} has the wrong speed/seed grid")
        matched_cells[actor] = cells
        expected[actor] = {}
        for (speed, seed), evaluation in cells.items():
            require(float(evaluation.get("objective_seconds", -1)) == 100.0,
                    f"matched reference is not a 100-second panel: {actor} v{speed} s{seed}")
            require(int(evaluation.get("horizon", -1)) == 200,
                    f"matched reference is not a 200-step panel: {actor} v{speed} s{seed}")
            require(evaluation.get("evaluation_seeds") == list(SCENARIOS),
                    "matched reference scenes differ from 90500-90507")
            expected[actor][speed] = expected[actor].get(speed, {})
            expected[actor][speed][seed] = {
                int(scene["scenario_seed"]): scene["initial_state_digest"]
                for scene in evaluation["scenarios"]}
            for scene in evaluation["scenarios"]:
                require(int(scene["scenario_seed"]) in SCENARIOS,
                        "matched reference scene outside 90500-90507")
    paper = panel(STAGES["independent_original"]["panel"], "original")
    require(set(paper) == {(speed, seed) for speed in SPEEDS for seed in TRAIN_SEEDS},
            "paper-original panel has the wrong speed/seed grid")
    for (speed, seed), evaluation in paper.items():
        require(float(evaluation.get("objective_seconds", -1)) == 100.0
                and int(evaluation.get("horizon", -1)) == 200,
                "paper-original panel is not 100 s / 200 steps")
        require(evaluation.get("evaluation_seeds") == list(SCENARIOS),
                "paper-original scenes differ from 90500-90507")
        for scene in evaluation["scenarios"]:
            scenario = int(scene["scenario_seed"])
            require(scene["initial_state_digest"] == expected["transformer"][speed][seed][scenario],
                    "paper-original digest differs from the registered matched trajectory")
    return expected, matched_cells, paper


# ---------------------------------------------------------------------------
# Panel construction and paired contrasts
# ---------------------------------------------------------------------------
def build_input_cells(rows: dict, actor: str, feedback: int,
                      matched_cells: dict) -> dict:
    cells = {}
    for (speed, seed), template in matched_cells[actor].items():
        scenarios = []
        for original in template["scenarios"]:
            scenario = int(original["scenario_seed"])
            key = (actor, feedback, speed, seed, scenario)
            require(key in rows, f"missing validated cell {key}")
            row = rows[key]
            require(row["digest"] == original["initial_state_digest"],
                    f"digest mismatch for {key}")
            scenarios.append(original | {"sum_rate_mbps": float(row["rate_mbps"])})
        cell = dict(template)
        cell["scenarios"] = scenarios
        cell["sum_rate_mbps"] = sum(scene["sum_rate_mbps"] for scene in scenarios) / len(scenarios)
        cells[speed, seed] = cell
    return cells


def run_contrasts(rows: dict, matched_cells: dict, paper_cells: dict) -> tuple[dict, list[dict]]:
    enriched = {
        "transformer": build_input_cells(rows, "transformer", 1, matched_cells),
        "track_mlp": build_input_cells(rows, "track_mlp", 1, matched_cells),
    }
    ablated = {
        "transformer": build_input_cells(rows, "transformer", 0, matched_cells),
        "track_mlp": build_input_cells(rows, "track_mlp", 0, matched_cells),
    }
    panels = {
        "enriched_tf_vs_enriched_mlp": (enriched["transformer"], enriched["track_mlp"]),
        "enriched_tf_vs_ablated_tf": (enriched["transformer"], ablated["transformer"]),
        "enriched_mlp_vs_ablated_mlp": (enriched["track_mlp"], ablated["track_mlp"]),
        "enriched_tf_vs_paper_original": (enriched["transformer"], paper_cells),
    }
    summaries, scene_rows = {}, []
    for name, treatment_label, reference_label, budget_equivalent, note in CONTRASTS:
        treatment, reference = panels[name]
        summary, paired = compute(treatment, reference)
        summaries[name] = {
            "treatment": treatment_label, "reference": reference_label,
            "budget_equivalent": budget_equivalent, "note": note,
            "summary": summary,
        }
        for row in paired:
            scene_rows.append({
                "contrast": name, "speed": row["speed"], "train_seed": row["train_seed"],
                "scenario": row["scenario"], "reference_mbps": f"{row['reference']:.6f}",
                "treatment_mbps": f"{row['treatment']:.6f}", "gain_mbps": f"{row['gain']:+.6f}",
                "digest": rows[("transformer", 1, row["speed"], row["train_seed"],
                               row["scenario"])]["digest"],
                "digest_ok": "true",
            })
    return summaries, scene_rows


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def fmt_gain(summary: dict, index: int) -> str:
    gain = float(summary["gain_mbps"][index])
    low, high = summary["gain_ci95"][index]
    return f"{gain:+.2f} [{float(low):+.2f}, {float(high):+.2f}]"


def render_report(summaries: dict, rows: dict) -> str:
    lines = [
        "# 干扰反馈开发实验：配对汇总", "",
        f"输入为 {len(rows)} 个 cell（{len(SPEEDS)} 速度 × {len(TRAIN_SEEDS)} 训练种子 × "
        f"{len(SCENARIOS)} 场景 × {len(ACTORS)} 个 Actor × {len(FEEDBACKS)} 个 feedback），"
        "每轨 200 步（100 秒）。所有 rate 均为有限非负值，digest 与已注册 matched-reference 轨迹逐场一致。",
        "四个对照均使用同一套 64 个场景配对（每对照 4×2×8），区间由 `report_paper_pairs.compute` 的配对重抽样给出。", "",
        "## 每速度配对差（treatment − reference，Mbps [95% CI]）", "",
        "| 对照 | 0 m/s | 5 m/s | 15 m/s | 30 m/s | 斜率（Mbps/(m/s)）[95% CI] |",
        "|---|---|---|---|---|---|",
    ]
    for name, item in summaries.items():
        summary = item["summary"]
        cells = " | ".join(fmt_gain(summary, index) for index in range(len(SPEEDS)))
        low, high = summary["slope_ci95"]
        lines.append(f"| {item['treatment']} vs {item['reference']} | {cells} | "
                     f"{float(summary['slope']):+.2f} [{float(low):+.2f}, {float(high):+.2f}] |")
    lines.extend([
        "", "## 趋势与配对", "",
        "斜率是四个速度点对速度的线性趋势；相邻差与族系区间见 `paired.json` 中每个对照的 "
        "`adjacent_mbps`、`adjacent_ci95` 和 `adjacent_familywise_ci95`。"
        "区间按训练种子与场景配对重抽样，不能把单条轨迹内的 200 个决策步当作独立重复。", "",
        "## 额外训练与覆盖成本", "",
        "每档速度用 16 条额外训练轨迹（3200 步）采集 160 个时隙，在每个时隙回放 30 个 UE 的各 9 种动作。"
        "两种 Actor、有无干扰反馈的两种估计器共用这些标签和原有 PPO 训练预算。另用四条轨迹作离线诊断。"
        "论文原版未使用这些额外的训练数据和回放计算，故该对照在 `paired.json` 中标记为 `budget_equivalent=false`。",
        "", "输入校验与对照实现：`scripts/report_paper_interference_feedback.py`；"
        "逐场配对见 `scenes.csv`，完整 summary 见 `paired.json`。", "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing scenes.csv")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        run = args.run.resolve()
        output = args.out.resolve()
        rows_raw = read_rows(run / "scenes.csv")
        expected, matched_cells, paper_cells = load_references()
        rows = validate_rows(rows_raw, expected)
        summaries, scene_rows = run_contrasts(rows, matched_cells, paper_cells)
        output.mkdir(parents=True, exist_ok=True)
        paired = {
            "meta": {
                "run": str(run.relative_to(ROOT)).replace("\\", "/") if run.is_relative_to(ROOT) else run.name,
                "rows": len(rows), "speeds": list(SPEEDS), "train_seeds": list(TRAIN_SEEDS),
                "scenarios": list(SCENARIOS), "actors": list(ACTORS), "feedbacks": list(FEEDBACKS),
                "episode_seconds": 100, "decision_steps": 200,
                "matched_reference": str(MATCHED_REFERENCE.relative_to(ROOT)).replace("\\", "/"),
                "paper_reference": str(Path(STAGES["independent_original"]["panel"]).relative_to(ROOT)).replace("\\", "/"),
                "validation": "one unique cell per actor/feedback/speed/seed/scenario; all digests matched",
            },
            "contrasts": summaries,
        }
        write_json(output / "paired.json", paired)
        with (output / "scenes.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(scene_rows[0]))
            writer.writeheader()
            writer.writerows(scene_rows)
        (output / "report.md").write_text(render_report(summaries, rows), encoding="utf8")
        print(f"wrote {len(scene_rows)} paired rows and {len(summaries)} contrasts to {output}")
        return 0
    except FeedbackError as error:
        print(f"[interference-feedback] ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
