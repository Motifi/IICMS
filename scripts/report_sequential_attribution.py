#!/usr/bin/env python
"""Independent paired verification and publication material for sequential attribution.

Reads the completed development/calibration sequential-decoder artifacts under
``reports/paper-mobile/development`` only:

* ``sequential-decoder`` and ``sequential-decoder-calibration``;
* each pool's ``scenes.csv``, ``no-actor.csv``, ``paired.json`` and
  ``tf-vs-no-actor.json``.

The per-scene rates and digests are cross-checked independently, and the
reported summaries are recomputed with paired seed/scene bootstrap resampling.
The two pools are always kept separate.  The paper-MAPPO per-scene reference
rates are read from the already registered development/calibration reference
panels only to make the tf-paper contrast independently checkable from
per-scene rates.

Outputs: attribution.csv, sequential-attribution.pdf (two publication panels),
and report.md.  No training, no blind-test access, no Git operations.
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

from scripts.report_paper_pairs import panel  # noqa: E402
from scripts.audit_actor_attribution import STAGES  # noqa: E402

SPEEDS = (0, 5, 15, 30)
ACTORS = ("transformer", "track_mlp")
SCENE_FIELDS = ("speed", "actor", "train_seed", "scenario", "sequential", "digest",
                "rate_mbps", "nonanchor_decisions")
NO_ACTOR_FIELDS = ("speed", "actor", "train_seed", "scenario", "sequential", "digest",
                   "rate_mbps", "nonanchor_decisions")
POOLS = {
    "development": {
        "dir": ROOT / "reports" / "paper-mobile" / "development" / "sequential-decoder",
        "seeds": (137, 251),
        "scenes": tuple(range(90500, 90508)),
        "paper_panel": STAGES["independent_original"]["panel"],
    },
    "calibration": {
        "dir": ROOT / "reports" / "paper-mobile" / "development" / "sequential-decoder-calibration",
        "seeds": (353, 467),
        "scenes": tuple(range(90600, 90608)),
        "paper_panel": ROOT / "analysis_outputs" / "paper_mobile" / "history_ablation_build" / "src" /
                       "analysis_outputs" / "paper_mobile" / "matched_cal_20b895fc47" /
                       "mc_20b895fc47_original_0",
    },
}
CONTRASTS = (
    ("tf_minus_matched_mlp", "matched_mlp", "TF − matched MLP"),
    ("tf_minus_no_actor", "no_actor", "TF − no-Actor sequential rule"),
    ("tf_minus_paper_mappo", "paper", "TF − paper MAPPO"),
)
EXPECTED_ROWS = 4 * 2 * 8 * 2 * 2
EXPECTED_NO_ACTOR = 4 * 8
OUT_DEFAULT = ROOT / "reports" / "paper-mobile" / "development" / "sequential-attribution"


class AttributionError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AttributionError(message)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path, fields: tuple[str, ...]) -> list[dict]:
    require(path.is_file(), f"missing input file: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None and set(reader.fieldnames) == set(fields),
                f"wrong fields in {path.name}: {reader.fieldnames}")
        rows = list(reader)
    require(len(rows) > 0, f"empty input: {path}")
    return rows


def parse_number(value, label: str, row_index: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise AttributionError(f"{label} row {row_index}: malformed number {value!r}") from error
    require(math.isfinite(number) and number >= 0.0,
            f"{label} row {row_index}: rate must be finite and non-negative")
    return number


def validate_unique_grid(rows: list[dict], seeds: tuple[int, ...], scenes: tuple[int, ...],
                         label: str) -> dict:
    require(len(rows) == EXPECTED_ROWS, f"{label}: expected {EXPECTED_ROWS} rows")
    expected = {(actor, sequential, speed, seed, scene)
                for actor in ACTORS for sequential in (0, 1)
                for speed in SPEEDS for seed in seeds for scene in scenes}
    seen = {}
    for index, row in enumerate(rows, start=2):
        try:
            speed = int(row["speed"])
            seed = int(row["train_seed"])
            scene = int(row["scenario"])
            sequential = int(row["sequential"])
            rate = parse_number(row["rate_mbps"], label, index)
        except (TypeError, ValueError) as error:
            raise AttributionError(f"{label} row {index}: malformed field ({error})") from error
        actor = row["actor"]
        require(actor in ACTORS and sequential in (0, 1), f"{label} row {index}: bad actor/sequential")
        require(speed in SPEEDS and seed in seeds and scene in scenes,
                f"{label} row {index}: value outside the pool")
        digest = row["digest"]
        require(len(digest) == 64, f"{label} row {index}: malformed digest")
        key = (actor, sequential, speed, seed, scene)
        require(key not in seen, f"{label}: duplicate cell {key}")
        seen[key] = (rate, digest)
    require(set(seen) == expected, f"{label}: incomplete grid")
    return seen


def validate_no_actor(rows: list[dict], seeds: tuple[int, ...], scenes: tuple[int, ...]) -> dict:
    require(len(rows) == EXPECTED_NO_ACTOR, "no-actor.csv: expected 32 rows")
    expected = {(speed, scene) for speed in SPEEDS for scene in scenes}
    seen = {}
    for index, row in enumerate(rows, start=2):
        try:
            speed = int(row["speed"])
            scene = int(row["scenario"])
            sequential = int(row["sequential"])
            rate = parse_number(row["rate_mbps"], "no-actor", index)
        except (TypeError, ValueError) as error:
            raise AttributionError(f"no-actor row {index}: malformed field ({error})") from error
        require(row["actor"] == "none" and sequential == 1,
                "no-actor.csv must contain only the sequential no-actor rule")
        require(speed in SPEEDS and scene in scenes, "no-actor.csv has a value outside the pool")
        require(len(row["digest"]) == 64, "no-actor.csv has a malformed digest")
        key = (speed, scene)
        require(key not in seen, f"no-actor.csv: duplicate cell {key}")
        seen[key] = (rate, row["digest"])
    require(set(seen) == expected, "no-actor.csv: incomplete grid")
    return seen


def load_paper_panel(path: Path, seeds: tuple[int, ...], scenes: tuple[int, ...]) -> dict:
    cells = panel(path, "original")
    require(set(cells) == {(speed, seed) for speed in SPEEDS for seed in seeds},
            "paper reference panel has the wrong speed/seed grid")
    result = {}
    for (speed, seed), evaluation in cells.items():
        require(evaluation.get("evaluation_seeds") == list(scenes)
                and evaluation.get("evaluation_phase") == "validation",
                "paper reference scenes/phase differ")
        require(int(evaluation.get("horizon", -1)) == 200
                and float(evaluation.get("objective_seconds", -1)) == 100.0,
                "paper reference is not 100 s / 200 steps")
        for scene in evaluation["scenarios"]:
            scenario = int(scene["scenario_seed"])
            rate = float(scene["sum_rate_mbps"])
            require(math.isfinite(rate) and rate >= 0.0, "paper reference rate is invalid")
            result[speed, seed, scenario] = (rate, scene["initial_state_digest"])
    return result


def validate_digests(stage_rows: dict, no_actor: dict, paper: dict,
                     seeds: tuple[int, ...], scenes: tuple[int, ...], label: str) -> None:
    """Every actor/rule/scenario in a pool must share one registered digest."""
    for speed in SPEEDS:
        for scene in scenes:
            digests = {stage_rows[actor, sequential, speed, seed, scene][1]
                       for actor in ACTORS for sequential in (0, 1) for seed in seeds}
            digests.add(no_actor[speed, scene][1])
            digests.update(paper[speed, seed, scene][1] for seed in seeds)
            require(len(digests) == 1,
                    f"{label}: digest disagreement for speed {speed} scene {scene}")
    for speed in SPEEDS:
        for seed in seeds:
            for scene in scenes:
                paper_digest = paper[speed, seed, scene][1]
                require(paper_digest == stage_rows["transformer", 1, speed, seed, scene][1],
                        f"{label}: paper digest mismatch at v{speed} s{seed} scene{scene}")


# ---------------------------------------------------------------------------
# Independent paired summary and bootstrap
# ---------------------------------------------------------------------------
def bootstrap_summary(delta: np.ndarray, reference: np.ndarray,
                      train_seeds: tuple[int, ...], scenario_seeds: tuple[int, ...],
                      draws: int = 10000, seed: int = 811) -> dict:
    """Paired seed/scene bootstrap; delta/reference have shape (speed, seed, scene)."""
    delta = np.asarray(delta, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    require(delta.shape == reference.shape and delta.ndim == 3, "paired arrays must be speed/seed/scene")
    nseeds, nscenes = delta.shape[1], delta.shape[2]
    require(len(train_seeds) == nseeds and len(scenario_seeds) == nscenes,
            "seed/scene labels do not match the paired matrices")
    rng = np.random.default_rng(seed)
    it = rng.integers(nseeds, size=(draws, nseeds, 1))
    isc = rng.integers(nscenes, size=(draws, 1, nscenes))

    def draw(values):
        return values[:, it, isc].mean(axis=(2, 3))

    def interval(values, tail=2.5):
        return np.percentile(values, [tail, 100.0 - tail], axis=-1).T.tolist()

    samples = draw(delta)
    gain = delta.mean(axis=(1, 2))
    base = reference.mean(axis=(1, 2))
    x = np.asarray(SPEEDS) - np.mean(SPEEDS)
    slope = x / (x @ x)
    return {
        "speeds": list(SPEEDS),
        "training_seeds": [int(v) for v in train_seeds],
        "scenario_seeds": [int(v) for v in scenario_seeds],
        "reference_mbps": base.tolist(),
        "treatment_mbps": (delta + reference).mean(axis=(1, 2)).tolist(),
        "gain_mbps": gain.tolist(),
        "gain_ci95": interval(samples),
        "gain_percent": (100.0 * gain / base).tolist(),
        "gain_percent_ci95": interval(100.0 * samples / draw(reference)),
        "slope": float(slope @ gain),
        "slope_ci95": interval(slope @ samples),
        "adjacent_mbps": np.diff(gain).tolist(),
        "adjacent_ci95": interval(np.diff(samples, axis=0)),
        "adjacent_familywise_ci95": interval(np.diff(samples, axis=0), 2.5 / 3.0),
        "mean_gain": float(gain.mean()),
        "mean_gain_ci95": interval(samples.mean(0)),
    }


def adjacent_directions(adjacent: list[float]) -> list[str]:
    return ["up" if value > 0 else "down" if value < 0 else "flat" for value in adjacent]


def compare_summary(actual: dict, expected: dict, label: str) -> float:
    """Compare every independently recomputed field with the supplied summary."""
    maximum = 0.0
    for key in ("reference_mbps", "treatment_mbps", "gain_mbps", "gain_ci95",
                "gain_percent", "gain_percent_ci95", "adjacent_mbps", "adjacent_ci95",
                "adjacent_familywise_ci95"):
        left = np.asarray(actual[key], dtype=float)
        right = np.asarray(expected[key], dtype=float)
        require(left.shape == right.shape, f"{label}: {key} shape differs")
        maximum = max(maximum, float(np.max(np.abs(left - right))))
        require(np.allclose(left, right, rtol=1e-10, atol=1e-8),
                f"{label}: {key} mismatch: {left} vs {right}")
    for key in ("slope", "mean_gain"):
        difference = abs(float(actual[key]) - float(expected[key]))
        maximum = max(maximum, difference)
        require(difference <= 1e-8, f"{label}: {key} mismatch")
    require(np.allclose(actual["slope_ci95"], expected["slope_ci95"], rtol=1e-10, atol=1e-8),
            f"{label}: slope CI mismatch")
    require(np.allclose(actual["mean_gain_ci95"], expected["mean_gain_ci95"],
                        rtol=1e-10, atol=1e-8), f"{label}: mean gain CI mismatch")
    return maximum


# ---------------------------------------------------------------------------
# Pool loading/checking
# ---------------------------------------------------------------------------
def load_pool(pool: str) -> dict:
    config = POOLS[pool]
    folder = config["dir"]
    seeds, scenes = config["seeds"], config["scenes"]
    registration = read_json(folder / "registration.json")
    require(tuple(registration.get("seeds", ())) == seeds,
            f"{pool}: training seed count/list is not exactly {seeds}")
    require(tuple(registration.get("validation", ())) == scenes,
            f"{pool}: validation scenes differ")
    stage_rows = validate_unique_grid(read_csv(folder / "scenes.csv", SCENE_FIELDS),
                                      seeds, scenes, pool)
    no_actor = validate_no_actor(read_csv(folder / "no-actor.csv", NO_ACTOR_FIELDS),
                                 seeds, scenes)
    paper = load_paper_panel(config["paper_panel"], seeds, scenes)
    validate_digests(stage_rows, no_actor, paper, seeds, scenes, pool)
    tf = np.empty((len(SPEEDS), len(seeds), len(scenes)), dtype=float)
    mlp = np.empty_like(tf)
    ref_paper = np.empty_like(tf)
    ref_no_actor = np.empty_like(tf)
    for i, speed in enumerate(SPEEDS):
        for j, seed in enumerate(seeds):
            for k, scene in enumerate(scenes):
                tf[i, j, k] = stage_rows["transformer", 1, speed, seed, scene][0]
                mlp[i, j, k] = stage_rows["track_mlp", 1, speed, seed, scene][0]
                ref_paper[i, j, k] = paper[speed, seed, scene][0]
                ref_no_actor[i, j, k] = no_actor[speed, scene][0]
    summaries = {
        "tf_minus_matched_mlp": bootstrap_summary(tf - mlp, mlp, seeds, scenes),
        "tf_minus_no_actor": bootstrap_summary(tf - ref_no_actor, ref_no_actor, seeds, scenes),
        "tf_minus_paper_mappo": bootstrap_summary(tf - ref_paper, ref_paper, seeds, scenes),
    }
    supplied = read_json(folder / "paired.json")
    tf_no_actor = read_json(folder / "tf-vs-no-actor.json")
    expected = {
        "tf_minus_matched_mlp": supplied["matched_mlp"],
        "tf_minus_no_actor": tf_no_actor,
        "tf_minus_paper_mappo": supplied["paper"],
    }
    max_errors = {name: compare_summary(summaries[name], expected[name], f"{pool}/{name}")
                  for name in summaries}
    return {
        "pool": pool, "seeds": seeds, "scenes": scenes, "summaries": summaries,
        "max_validation_error": max_errors,
        "rows": len(stage_rows), "no_actor_rows": len(no_actor),
        "paper_panel": str(config["paper_panel"].relative_to(ROOT)).replace("\\", "/"),
    }


# ---------------------------------------------------------------------------
# CSV / figure / report
# ---------------------------------------------------------------------------
def write_csv(path: Path, pools: dict) -> None:
    fields = ("pool", "contrast", "speed", "reference_mbps", "treatment_mbps",
              "absolute_gain_mbps", "absolute_gain_ci95_low", "absolute_gain_ci95_high",
              "relative_gain_percent", "relative_gain_ci95_low", "relative_gain_ci95_high",
              "adjacent_speed_change_mbps", "adjacent_direction")
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for pool_name, pool in pools.items():
            for contrast, _, _ in CONTRASTS:
                summary = pool["summaries"][contrast]
                adjacent = summary["adjacent_mbps"]
                directions = adjacent_directions(adjacent)
                for index, speed in enumerate(SPEEDS):
                    writer.writerow({
                        "pool": pool_name, "contrast": contrast, "speed": speed,
                        "reference_mbps": f"{summary['reference_mbps'][index]:.6f}",
                        "treatment_mbps": f"{summary['treatment_mbps'][index]:.6f}",
                        "absolute_gain_mbps": f"{summary['gain_mbps'][index]:+.6f}",
                        "absolute_gain_ci95_low": f"{summary['gain_ci95'][index][0]:+.6f}",
                        "absolute_gain_ci95_high": f"{summary['gain_ci95'][index][1]:+.6f}",
                        "relative_gain_percent": f"{summary['gain_percent'][index]:+.6f}",
                        "relative_gain_ci95_low": f"{summary['gain_percent_ci95'][index][0]:+.6f}",
                        "relative_gain_ci95_high": f"{summary['gain_percent_ci95'][index][1]:+.6f}",
                        "adjacent_speed_change_mbps": ("" if index + 1 >= len(SPEEDS)
                                                       else f"{adjacent[index]:+.6f}"),
                        "adjacent_direction": ("" if index + 1 >= len(SPEEDS)
                                               else directions[index]),
                    })


def write_figure(path: Path, pools: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"development": "#1f4e79", "calibration": "#b45309"}
    labels = {"development": "development (90500–90507)", "calibration": "calibration (90600–90607)"}
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=False)
    for axis, contrast, title in (
        (axes[0], "tf_minus_matched_mlp", "(a) TF − matched MLP"),
        (axes[1], "tf_minus_no_actor", "(b) TF − no-Actor sequential rule")):
        for pool_name in ("development", "calibration"):
            summary = pools[pool_name]["summaries"][contrast]
            gain = np.asarray(summary["gain_mbps"], dtype=float)
            ci = np.asarray(summary["gain_ci95"], dtype=float)
            axis.errorbar(
                SPEEDS, gain, yerr=np.vstack([gain - ci[:, 0], ci[:, 1] - gain]),
                color=colors[pool_name], marker="o", markersize=3.8, linewidth=1.3,
                capsize=3.0, elinewidth=1.0, label=labels[pool_name])
        axis.axhline(0.0, color="0.25", linewidth=0.8, linestyle="--")
        axis.set_title(title, fontsize=9.0)
        axis.set_xlabel("Speed (m/s)", fontsize=8.5)
        axis.set_ylabel("Gain over reference (Mbps)", fontsize=8.5)
        axis.set_xticks(SPEEDS)
        axis.tick_params(labelsize=7.8)
        axis.grid(True, linewidth=0.35, alpha=0.35)
        axis.legend(fontsize=7.0, frameon=False, loc="best")
    figure.tight_layout(pad=0.8)
    figure.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(figure)


def fmt_ci(ci: list) -> str:
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def write_report(path: Path, pools: dict) -> None:
    lines = [
        "# 顺序归因：独立数据复核与出版材料", "",
        "本报告只使用已完成的开发与校准顺序解码数据，两个池分别计算，不跨池混合。"
        "开发池为场景 90500–90507、**2 个训练种子（137、251）**；"
        "校准池为场景 90600–90607、**2 个训练种子（353、467）**。"
        "每个 per-scene rate 已独立检查为有限非负值，digest 与已登记轨迹及 paper 参考逐场一致。", "",
        "## 对照与统计口径", "",
        "三个对照均以 TF 为 treatment：`TF − matched MLP`、`TF − no-Actor sequential rule`、"
        "`TF − paper MAPPO`。绝对/相对增益使用 treatment−reference；"
        "区间按**训练种子与场景配对**重抽样 10000 次（种子 811，与已登记 summary 相同），"
        "每条 200 步轨迹先聚合为场景均值，不把决策步当独立重复。", "",
        "## 独立复核结果", "",
        "| 池 | 行数 | no-Actor 行数 | 与提供 summary 的最大绝对差 |",
        "|---|---:|---:|---:|",
    ]
    for name, pool in pools.items():
        max_error = max(pool["max_validation_error"].values())
        lines.append(f"| {name} | {pool['rows']} | {pool['no_actor_rows']} | {max_error:.3e} |")
    lines.extend(["", "四个速度的绝对增益、相对增益、95% CI 和相邻速度方向如下。"
                  "相对增益单位为 %，绝对增益单位为 Mbps。", ""])
    for name, pool in pools.items():
        lines.extend([f"### {name}", "",
                      "| 对照 | 速度 | 参考 Mbps | TF Mbps | 绝对增益 [95% CI] | 相对增益 % [95% CI] | 相邻速度方向 |",
                      "|---|---:|---:|---:|---|---|---|"])
        for contrast, _, title in CONTRASTS:
            summary = pool["summaries"][contrast]
            adjacent = adjacent_directions(summary["adjacent_mbps"])
            for index, speed in enumerate(SPEEDS):
                lines.append(
                    f"| {title} | {speed} | {summary['reference_mbps'][index]:.2f} | "
                    f"{summary['treatment_mbps'][index]:.2f} | "
                    f"{summary['gain_mbps'][index]:+.2f} {fmt_ci(summary['gain_ci95'][index])} | "
                    f"{summary['gain_percent'][index]:+.2f} {fmt_ci(summary['gain_percent_ci95'][index])} | "
                    f"{adjacent[index] if index < len(adjacent) else '—'} |")
        lines.append("")
    lines.extend([
        "## 出版图", "",
        "![sequential attribution](sequential-attribution.pdf)", "",
        "两面板分别显示开发/校准池的 `TF − matched MLP` 与 `TF − no-Actor` 逐速度绝对增益、95% CI 和零线；"
        "图中误差棒为配对重抽样区间，不是决策步的标准误。", "",
        "## 边界", "",
        "- 不跨开发/校准池混算；每个池训练种子数量均为 2，未用盲测数据。",
        "- paper MAPPO 的逐场参考来自已注册开发/校准参考面板，用于独立配对核验；未重新训练。",
        "- 本复核不改变主实验协议或代码。", "",
    ])
    path.write_text("\n".join(lines), encoding="utf8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args(argv)
    try:
        output = args.out.resolve()
        pools = {name: load_pool(name) for name in POOLS}
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "attribution.csv", pools)
        write_figure(output / "sequential-attribution.pdf", pools)
        write_report(output / "report.md", pools)
        print(f"wrote {output}")
        return 0
    except AttributionError as error:
        print(f"[sequential-attribution] ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
