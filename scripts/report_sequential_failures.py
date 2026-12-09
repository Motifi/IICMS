#!/usr/bin/env python
"""Failure-scenario attribution for the completed sequential-credit training.

The appended-training Transformer is compared with:

* its own initial policy (the ``sequential=1`` Transformer rows of the
  completed sequential-decoder run);
* the appended-training matched MLP (``sequential=1``, track_mlp).

Pairs are exact on (speed, training seed, scenario, digest).  Only the two
completed development artifacts are read.  The report is descriptive: each
speed contains 2 training seeds x 8 scenes = 16 whole-trajectory rates, not
200 independent decision-step samples.

Outputs: reports/paper-mobile/development/sequential-credit/failures.md and
failures.csv.  No training, no blind-test access, no Git operations.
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

SPEEDS = (0, 5, 15, 30)
SEEDS = (137, 251)
SCENARIOS = tuple(range(90500, 90508))
ACTORS = ("transformer", "track_mlp")
CREDIT_DIR = ROOT / "reports" / "paper-mobile" / "development" / "sequential-credit"
INITIAL_DIR = ROOT / "reports" / "paper-mobile" / "development" / "sequential-decoder"
CREDIT_SCENES = CREDIT_DIR / "scenes.csv"
INITIAL_SCENES = INITIAL_DIR / "scenes.csv"
OUT_MD = CREDIT_DIR / "failures.md"
OUT_CSV = CREDIT_DIR / "failures.csv"
CREDIT_FIELDS = ("speed", "train_seed", "actor", "scenario", "digest", "rate_mbps",
                 "nonanchor_decisions")
INITIAL_FIELDS = ("speed", "actor", "train_seed", "scenario", "sequential", "digest",
                  "rate_mbps", "nonanchor_decisions")
PAIR_FIELDS = ("speed", "train_seed", "scenario", "initial_tf_mbps", "credit_tf_mbps",
               "delta_vs_initial_mbps", "credit_mlp_mbps", "delta_vs_mlp_mbps",
               "negative_vs_initial", "negative_vs_mlp", "initial_anchor_changes",
               "credit_tf_anchor_changes", "credit_mlp_anchor_changes", "digest")


class FailureError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise FailureError(message)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path, fields: tuple[str, ...]) -> list[dict]:
    require(path.is_file(), f"missing input: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None and set(reader.fieldnames) == set(fields),
                f"{path.name}: wrong fields {reader.fieldnames}")
        rows = list(reader)
    return rows


def finite_nonnegative(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise FailureError(f"{label}: malformed rate {value!r}") from error
    require(math.isfinite(number) and number >= 0.0, f"{label}: rate must be finite non-negative")
    return number


def nonnegative_count(value, label: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise FailureError(f"{label}: malformed anchor-change count {value!r}") from error
    require(number >= 0, f"{label}: anchor-change count must be non-negative")
    return number


def validate_credit(rows: list[dict]) -> dict:
    require(len(rows) == 128, f"sequential-credit: expected 128 rows, got {len(rows)}")
    seen = {}
    for index, row in enumerate(rows, start=2):
        try:
            speed = int(row["speed"])
            seed = int(row["train_seed"])
            scenario = int(row["scenario"])
        except (TypeError, ValueError) as error:
            raise FailureError(f"sequential-credit row {index}: malformed key") from error
        actor = row["actor"]
        require(actor in ACTORS and speed in SPEEDS and seed in SEEDS and scenario in SCENARIOS,
                f"sequential-credit row {index}: value outside the completed grid")
        require(len(row["digest"]) == 64, f"sequential-credit row {index}: malformed digest")
        key = (actor, speed, seed, scenario)
        require(key not in seen, f"sequential-credit: duplicate cell {key}")
        seen[key] = {
            "rate": finite_nonnegative(row["rate_mbps"], f"sequential-credit row {index}"),
            "changes": nonnegative_count(row["nonanchor_decisions"],
                                         f"sequential-credit row {index}"),
            "digest": row["digest"],
        }
    expected = {(actor, speed, seed, scenario)
                for actor in ACTORS for speed in SPEEDS for seed in SEEDS for scenario in SCENARIOS}
    require(set(seen) == expected, "sequential-credit: incomplete grid")
    return seen


def validate_initial(rows: list[dict]) -> dict:
    selected = [row for row in rows if row["sequential"] == "1"]
    require(len(selected) == 128, f"sequential-decoder sequential=1: expected 128 rows, got {len(selected)}")
    seen = {}
    for index, row in enumerate(selected, start=2):
        try:
            speed = int(row["speed"])
            seed = int(row["train_seed"])
            scenario = int(row["scenario"])
        except (TypeError, ValueError) as error:
            raise FailureError(f"initial row {index}: malformed key") from error
        actor = row["actor"]
        require(actor in ACTORS and speed in SPEEDS and seed in SEEDS and scenario in SCENARIOS,
                f"initial row {index}: value outside the completed grid")
        require(len(row["digest"]) == 64, f"initial row {index}: malformed digest")
        key = (actor, speed, seed, scenario)
        require(key not in seen, f"sequential-decoder: duplicate sequential=1 cell {key}")
        seen[key] = {
            "rate": finite_nonnegative(row["rate_mbps"], f"initial row {index}"),
            "changes": nonnegative_count(row["nonanchor_decisions"], f"initial row {index}"),
            "digest": row["digest"],
        }
    expected = {(actor, speed, seed, scenario)
                for actor in ACTORS for speed in SPEEDS for seed in SEEDS for scenario in SCENARIOS}
    require(set(seen) == expected, "sequential-decoder sequential=1: incomplete grid")
    return seen


def pair_scenes(credit: dict, initial: dict) -> list[dict]:
    """Exact (speed, seed, scenario, digest) pairing; returns one row per cell."""
    pairs = []
    for speed in SPEEDS:
        for seed in SEEDS:
            for scenario in SCENARIOS:
                key_tf = ("transformer", speed, seed, scenario)
                key_mlp = ("track_mlp", speed, seed, scenario)
                require(key_tf in credit, f"missing credit Transformer {key_tf}")
                require(key_mlp in credit, f"missing credit MLP {key_mlp}")
                require(key_tf in initial, f"missing initial Transformer {key_tf}")
                require(initial[key_tf]["digest"] == credit[key_tf]["digest"],
                        f"digest mismatch between initial and credit Transformer {key_tf}")
                require(credit[key_tf]["digest"] == credit[key_mlp]["digest"],
                        f"digest mismatch between credit Transformer and MLP {key_tf}")
                initial_rate = initial[key_tf]["rate"]
                credit_rate = credit[key_tf]["rate"]
                mlp_rate = credit[key_mlp]["rate"]
                pairs.append({
                    "speed": speed, "train_seed": seed, "scenario": scenario,
                    "initial_tf_mbps": initial_rate, "credit_tf_mbps": credit_rate,
                    "delta_vs_initial_mbps": credit_rate - initial_rate,
                    "credit_mlp_mbps": mlp_rate, "delta_vs_mlp_mbps": credit_rate - mlp_rate,
                    "negative_vs_initial": credit_rate - initial_rate < 0.0,
                    "negative_vs_mlp": credit_rate - mlp_rate < 0.0,
                    "initial_anchor_changes": initial[key_tf]["changes"],
                    "credit_tf_anchor_changes": credit[key_tf]["changes"],
                    "credit_mlp_anchor_changes": credit[key_mlp]["changes"],
                    "digest": credit[key_tf]["digest"],
                })
    require(len(pairs) == 64, f"expected 64 paired cells, got {len(pairs)}")
    return pairs


def verify_paired(pairs: list[dict], paired: dict) -> float:
    """Recompute per-speed means and compare with the registered paired summary."""
    maximum = 0.0
    for contrast, treatment_key, reference_key in (
        ("initial_tf", "delta_vs_initial_mbps", "initial_tf_mbps"),
        ("matched_mlp", "delta_vs_mlp_mbps", "credit_mlp_mbps"),
    ):
        summary = paired[contrast]
        require(summary["speeds"] == list(SPEEDS), f"{contrast}: speed list differs")
        require(summary["training_seeds"] == list(SEEDS), f"{contrast}: seed list differs")
        require(summary["scenario_seeds"] == list(SCENARIOS), f"{contrast}: scenario list differs")
        for index, speed in enumerate(SPEEDS):
            cells = [row for row in pairs if row["speed"] == speed]
            reference = np.mean([row[reference_key] for row in cells])
            treatment = np.mean([row["credit_tf_mbps"] for row in cells])
            gain = np.mean([row[treatment_key] for row in cells])
            expected = (summary["reference_mbps"][index], summary["treatment_mbps"][index],
                        summary["gain_mbps"][index])
            for label, actual, wanted in (("reference", reference, expected[0]),
                                          ("treatment", treatment, expected[1]),
                                          ("gain", gain, expected[2])):
                difference = abs(float(actual) - float(wanted))
                maximum = max(maximum, difference)
                require(difference <= 1e-9, f"{contrast} v{speed} {label} differs from paired.json")
    return maximum


def per_speed_stats(pairs: list[dict], speed: int, delta_key: str) -> dict:
    rows = [row for row in pairs if row["speed"] == speed]
    values = np.asarray([row[delta_key] for row in rows], dtype=float)
    by_seed = {seed: np.asarray([row[delta_key] for row in rows if row["train_seed"] == seed])
               for seed in SEEDS}
    negatives = [f"{row['train_seed']}:{row['scenario']}" for row in rows if row[delta_key] < 0.0]
    return {
        "speed": speed, "mean": float(values.mean()),
        "min": float(values.min()), "max": float(values.max()),
        "seed_means": {seed: float(by_seed[seed].mean()) for seed in SEEDS},
        "negative_count": len(negatives), "negative_cells": negatives,
        "cells": len(rows),
    }


def anchor_stats(pairs: list[dict], speed: int, key: str) -> tuple[float, int, int]:
    values = [row[key] for row in pairs if row["speed"] == speed]
    return float(np.mean(values)), int(min(values)), int(max(values))


def write_csv(path: Path, pairs: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        for row in pairs:
            writer.writerow({
                "speed": row["speed"], "train_seed": row["train_seed"],
                "scenario": row["scenario"],
                "initial_tf_mbps": f"{row['initial_tf_mbps']:.6f}",
                "credit_tf_mbps": f"{row['credit_tf_mbps']:.6f}",
                "delta_vs_initial_mbps": f"{row['delta_vs_initial_mbps']:+.6f}",
                "credit_mlp_mbps": f"{row['credit_mlp_mbps']:.6f}",
                "delta_vs_mlp_mbps": f"{row['delta_vs_mlp_mbps']:+.6f}",
                "negative_vs_initial": str(row["negative_vs_initial"]).lower(),
                "negative_vs_mlp": str(row["negative_vs_mlp"]).lower(),
                "initial_anchor_changes": row["initial_anchor_changes"],
                "credit_tf_anchor_changes": row["credit_tf_anchor_changes"],
                "credit_mlp_anchor_changes": row["credit_mlp_anchor_changes"],
                "digest": row["digest"],
            })


def write_report(path: Path, pairs: list[dict], paired: dict, max_error: float) -> None:
    initial_stats = {speed: per_speed_stats(pairs, speed, "delta_vs_initial_mbps")
                      for speed in SPEEDS}
    mlp_stats = {speed: per_speed_stats(pairs, speed, "delta_vs_mlp_mbps")
                 for speed in SPEEDS}
    lines = [
        "# Sequential-credit 失败场景归因", "",
        "数据仅来自已完成的 `sequential-credit/scenes.csv` 与 `sequential-decoder/scenes.csv` 的 "
        "`sequential=1` 初始策略；按速度、训练种子、场景与 digest 精确配对。"
        "每个速度只有 **2 个训练种子 × 8 个场景 = 16 条整场轨迹**，以下分项均为描述性汇总，"
        "不是 200 个决策步的独立重复，也没有推断性显著性声明。", "",
        "## 配对与核对", "",
        f"- 追加训练 Transformer 相对自身初始值：64 个配对 cell；均值与 `paired.json` 的 "
        f"`initial_tf` 最大差 {max_error:.3e} Mbps。",
        f"- 追加训练 Transformer 相对同样追加训练的 MLP：64 个配对 cell；均值与 "
        f"`paired.json` 的 `matched_mlp` 最大差 {max_error:.3e} Mbps。",
        "- 所有 cell 的初始/追加 Transformer 与追加 MLP digest 相等；负差保留符号，不做截断。", "",
        "## 相对自身初始值", "",
        "| 速度 | 初始 TF Mbps | 追加 TF Mbps | 均值 Δ [范围] | seed 137 均值 | seed 251 均值 | 负差格数 | 负差 cell（种子:场景） |",
        "|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for speed in SPEEDS:
        cells = [row for row in pairs if row["speed"] == speed]
        stats = initial_stats[speed]
        lines.append(
            f"| {speed} | {np.mean([r['initial_tf_mbps'] for r in cells]):.2f} | "
            f"{np.mean([r['credit_tf_mbps'] for r in cells]):.2f} | "
            f"{stats['mean']:+.2f} [{stats['min']:+.2f}, {stats['max']:+.2f}] | "
            f"{stats['seed_means'][137]:+.2f} | {stats['seed_means'][251]:+.2f} | "
            f"{stats['negative_count']}/16 | {', '.join(stats['negative_cells']) or '—'} |")
    lines.extend([
        "", "## 相对同样追加训练的 MLP", "",
        "| 速度 | 追加 MLP Mbps | 追加 TF Mbps | 均值 Δ [范围] | seed 137 均值 | seed 251 均值 | 负差格数 | 负差 cell（种子:场景） |",
        "|---:|---:|---:|---|---:|---:|---:|---|",
    ])
    for speed in SPEEDS:
        cells = [row for row in pairs if row["speed"] == speed]
        stats = mlp_stats[speed]
        lines.append(
            f"| {speed} | {np.mean([r['credit_mlp_mbps'] for r in cells]):.2f} | "
            f"{np.mean([r['credit_tf_mbps'] for r in cells]):.2f} | "
            f"{stats['mean']:+.2f} [{stats['min']:+.2f}, {stats['max']:+.2f}] | "
            f"{stats['seed_means'][137]:+.2f} | {stats['seed_means'][251]:+.2f} | "
            f"{stats['negative_count']}/16 | {', '.join(stats['negative_cells']) or '—'} |")
    lines.extend([
        "", "## 原始锚动作改变次数", "",
        "`nonanchor_decisions` 是每条完整轨迹中相对原始锚动作发生改变的决定次数；"
        "下表为该速度 16 条轨迹的均值与范围。", "",
        "| 速度 | 初始 TF 均值 [最小, 最大] | 追加 TF 均值 [最小, 最大] | 追加 MLP 均值 [最小, 最大] |",
        "|---:|---:|---:|---:|",
    ])
    for speed in SPEEDS:
        values = []
        for key in ("initial_anchor_changes", "credit_tf_anchor_changes", "credit_mlp_anchor_changes"):
            mean, low, high = anchor_stats(pairs, speed, key)
            values.append(f"{mean:.1f} [{low}, {high}]")
        lines.append(f"| {speed} | " + " | ".join(values) + " |")
    lines.extend([
        "", "## 说明与来源", "",
        "- 单位是每条连续 200 步（100 秒）轨迹的平均交付率；差值单位为 Mbps，"
        "负值表示追加训练 Transformer 低于比较对象。",
        "- 初始值来自 `sequential-decoder/scenes.csv` 中 `sequential=1` 的 Transformer；"
        "追加行为来自 `sequential-credit/scenes.csv`；二者只按同速度/种子/场景/digest 配对。",
        "- 每个速度仅 2×8 条整场轨迹，负差格数和范围是描述性失败归因，不构成显著性结论。",
        "- 逐 cell 的有符号差值、两个负差标记与锚动作改变次数见 `failures.csv`。",
        "", "复现命令：`.\.venv\Scripts\python.exe .\scripts\\report_sequential_failures.py`", "",
    ])
    path.write_text("\n".join(lines), encoding="utf8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        credit = validate_credit(read_csv(CREDIT_SCENES, CREDIT_FIELDS))
        initial = validate_initial(read_csv(INITIAL_SCENES, INITIAL_FIELDS))
        pairs = pair_scenes(credit, initial)
        paired = read_json(CREDIT_DIR / "paired.json")
        max_error = verify_paired(pairs, paired)
        write_csv(OUT_CSV, pairs)
        write_report(OUT_MD, pairs, paired, max_error)
        print(f"wrote {OUT_MD} and {OUT_CSV} ({len(pairs)} cells, {max_error:.3e} max check)")
        return 0
    except FailureError as error:
        print(f"[sequential-failures] ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
