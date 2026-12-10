#!/usr/bin/env python
"""Summarize the mode/size realized-channel headroom diagnostic.

Reads the completed (or still growing) development diagnostic:

    reports/paper-mobile/development/mode-size-headroom/slots.csv

and validates it against:

    reports/paper-mobile/development/prefix-credit-diagnostic/slots.csv

The two files must have exactly the same 640 focal records keyed by
(speed, scene, step, ue).  The factual team rate and the oracle gain must agree
across files, and every mode-size record must satisfy

    within_mode_gain + additional_mode_gain == oracle_gain.

The report summarizes, per scene and per speed, the two per-focus realized-CSI
upper bounds (within-mode/size gain and additional-mode gain), tie rates, and
bootstrap intervals.  This is a retrospective diagnostic only: it uses the
privileged realized channel of a fixed greedy trajectory, is not an online
policy decision rule, and is not an overall system-gain estimate.

Run from the repository root:
    .\.venv\Scripts\python.exe .\scripts\report_mode_size_headroom.py

No GPU is used.  The script writes only the report.md inside the diagnostic
directory; it does not modify slots.csv or restart collection.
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

BASE = ROOT / "reports" / "paper-mobile" / "development"
HEADROOM = BASE / "mode-size-headroom"
PREFIX = BASE / "prefix-credit-diagnostic"
HEADROOM_FIELDS = ("speed", "scene", "step", "ue", "factual_mbps", "default", "default_mode",
                   "within_mode_gain", "additional_mode_gain", "oracle_gain", "optimal_modes",
                   "joint_ties", "all_cb_equivalent", "best_JT", "best_CB", "best_NC")
PREFIX_FIELDS = ("speed", "scene", "step", "ue", "greedy_action", "sampled_action",
                 "factual_mbps", "sampled_profile_mbps", "greedy_oracle_gain",
                 "sampled_choice_gain", "loss_from_sampled_ranking",
                 "joint_optimum_compatible")
SPEEDS = (0, 5, 15, 30)
TOTAL_RECORDS = 640


class ReportError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ReportError(message)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path, fields: tuple[str, ...]) -> list[dict]:
    require(path.is_file(), f"missing input: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None and set(reader.fieldnames) == set(fields),
                f"{path.name}: unexpected fields")
        rows = list(reader)
    require(len(rows) == TOTAL_RECORDS, f"{path.name}: expected {TOTAL_RECORDS} rows, got {len(rows)}")
    return rows


def finite(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ReportError(f"{label}: malformed number {value!r}") from error
    require(math.isfinite(number), f"{label}: expected finite number")
    return number


def key_of(row: dict) -> tuple[int, int, int, int]:
    try:
        return (int(row["speed"]), int(row["scene"]), int(row["step"]), int(row["ue"]))
    except (TypeError, ValueError) as error:
        raise ReportError(f"malformed key in row {row!r}") from error


def validate_registration() -> dict:
    head = read_json(HEADROOM / "registration.json")
    prefix = read_json(PREFIX / "registration.json")
    for key in ("scenes", "training_slots", "speeds", "focal_users", "model_seed", "actor"):
        require(head.get(key) == prefix.get(key),
                f"registrations differ on {key}")
    require(set(head["speeds"]) == set(SPEEDS), "speeds must be 0/5/15/30")
    require(len(head["scenes"]) == 8, "expected eight development scenes")
    require(len(head["training_slots"]) == 10, "expected ten training slots")
    require(int(head["focal_users"]) == 2, "expected two focal users per slot")
    require(head.get("mode_size_decomposition") is True, "mode_size_decomposition must be enabled")
    require(head.get("method") == prefix.get("method"),
            "the two diagnostics must use the same method")
    return head


def load_and_validate() -> tuple[list[dict], dict]:
    registration = validate_registration()
    head_rows = [dict(row) for row in read_csv(HEADROOM / "slots.csv", HEADROOM_FIELDS)]
    prefix_rows = [dict(row) for row in read_csv(PREFIX / "slots.csv", PREFIX_FIELDS)]
    head = {}
    for index, row in enumerate(head_rows, start=2):
        key = key_of(row)
        require(key not in head, f"duplicate headroom key {key}")
        head[key] = row
    prefix = {}
    for index, row in enumerate(prefix_rows, start=2):
        key = key_of(row)
        require(key not in prefix, f"duplicate prefix key {key}")
        prefix[key] = row
    require(len(head) == len(prefix) == TOTAL_RECORDS, "expected 640 unique records in each file")
    require(set(head) == set(prefix), "headroom and prefix keys differ")

    # Every speed/scene/step must contain exactly two focal UEs.
    group_counts = {}
    for speed, scene, step, ue in head:
        group_counts[speed, scene, step] = group_counts.get((speed, scene, step), 0) + 1
    require(all(count == 2 for count in group_counts.values()),
            "each speed/scene/step must contain exactly two focal UEs")
    require(len(group_counts) == 4 * 8 * 10, "expected 320 speed/scene/step groups")

    factual_errors, oracle_errors, decomposition_errors = [], [], []
    records = []
    for key, row in head.items():
        speed, scene, step, ue = key
        factual = finite(row["factual_mbps"], f"headroom {key} factual")
        prefix_factual = finite(prefix[key]["factual_mbps"], f"prefix {key} factual")
        within = finite(row["within_mode_gain"], f"headroom {key} within")
        additional = finite(row["additional_mode_gain"], f"headroom {key} additional")
        oracle = finite(row["oracle_gain"], f"headroom {key} oracle")
        prefix_oracle = finite(prefix[key]["greedy_oracle_gain"], f"prefix {key} greedy oracle")
        factual_errors.append(abs(factual - prefix_factual))
        oracle_errors.append(abs(oracle - prefix_oracle))
        decomposition_errors.append(abs(within + additional - oracle))
        require(abs(factual - prefix_factual) <= 1e-7,
                f"team/factual rate mismatch at {key}")
        require(abs(oracle - prefix_oracle) <= 1e-7,
                f"oracle gain mismatch at {key}")
        require(abs(within + additional - oracle) <= 1e-9,
                f"within + additional != oracle at {key}")
        default_mode = int(row["default_mode"])
        optimal_modes = int(row["optimal_modes"])
        joint_ties = int(row["joint_ties"])
        all_cb = int(row["all_cb_equivalent"])
        require(default_mode in (0, 1, 2), f"invalid default_mode at {key}")
        require(1 <= optimal_modes <= 3, f"invalid optimal_modes at {key}")
        require(joint_ties >= 1, f"invalid joint_ties at {key}")
        require(all_cb in (0, 1), f"invalid all_cb_equivalent at {key}")
        records.append({
            "speed": speed, "scene": scene, "step": step, "ue": ue,
            "factual": factual, "within": within, "additional": additional,
            "oracle": oracle, "default_mode": default_mode,
            "optimal_modes": optimal_modes, "joint_ties": joint_ties,
            "all_cb_equivalent": all_cb,
        })
    require(max(factual_errors) <= 1e-7, "factual team rates differ across diagnostics")
    require(max(oracle_errors) <= 1e-7, "oracle gains differ across diagnostics")
    require(max(decomposition_errors) <= 1e-9, "mode-size decomposition does not close")
    return records, registration


def bootstrap_mean(values: np.ndarray, draws: int = 5000, seed: int = 811) -> tuple[float, list]:
    values = np.asarray(values, dtype=float)
    require(values.size > 0, "empty bootstrap input")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(draws, values.size))
    samples = values[indices].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(values.mean()), [float(low), float(high)]


def by_scene(records: list[dict], speed: int, scene: int) -> list[dict]:
    return [record for record in records
            if record["speed"] == speed and record["scene"] == scene]


def summarize(records: list[dict]) -> tuple[list[dict], list[dict]]:
    scene_rows = []
    for speed in SPEEDS:
        for scene in sorted({record["scene"] for record in records}):
            group = by_scene(records, speed, scene)
            scene_rows.append({
                "speed": speed, "scene": scene, "n": len(group),
                "within_mean": np.mean([r["within"] for r in group]),
                "additional_mean": np.mean([r["additional"] for r in group]),
                "oracle_mean": np.mean([r["oracle"] for r in group]),
                "tie_rate": np.mean([r["joint_ties"] > 1 for r in group]),
                "mode_tie_rate": np.mean([r["optimal_modes"] > 1 for r in group]),
            })
    speed_rows = []
    for speed in SPEEDS:
        groups = [row for row in scene_rows if row["speed"] == speed]
        require(len(groups) == 8, f"expected eight scene summaries at speed {speed}")
        # Speed intervals use scene-level means as the resampling unit; focal
        # observations within a scene are not treated as independent scenes.
        within_mean, within_ci = bootstrap_mean(np.array([row["within_mean"] for row in groups]),
                                                seed=6000 + speed)
        additional_mean, additional_ci = bootstrap_mean(
            np.array([row["additional_mean"] for row in groups]), seed=6100 + speed)
        oracle_mean, oracle_ci = bootstrap_mean(
            np.array([row["oracle_mean"] for row in groups]), seed=6200 + speed)
        tie_mean, tie_ci = bootstrap_mean(np.array([row["tie_rate"] for row in groups]),
                                          seed=6300 + speed)
        mode_tie_mean, mode_tie_ci = bootstrap_mean(
            np.array([row["mode_tie_rate"] for row in groups]), seed=6400 + speed)
        speed_rows.append({
            "speed": speed, "n_scenes": 8,
            "within_mean": within_mean, "within_ci": within_ci,
            "additional_mean": additional_mean, "additional_ci": additional_ci,
            "oracle_mean": oracle_mean, "oracle_ci": oracle_ci,
            "tie_rate": tie_mean, "tie_ci": tie_ci,
            "mode_tie_rate": mode_tie_mean, "mode_tie_ci": mode_tie_ci,
        })
    return scene_rows, speed_rows


def ci_text(ci: list) -> str:
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def write_report(registration: dict, records: list[dict], scene_rows: list[dict],
                 speed_rows: list[dict], factual_errors: list[float],
                 oracle_errors: list[float], decomposition_errors: list[float]) -> None:
    lines = [
        "# Mode / size realized-channel headroom（开发诊断）", "",
        f"数据：`mode-size-headroom/slots.csv`，{len(records)} 条逐焦点记录；"
        f"场景 {registration['scenes']}，训练时隙 {registration['training_slots']}，"
        "每个时隙两个焦点 UE，四档速度 0/5/15/30。"
        "已与 `prefix-credit-diagnostic/slots.csv` 按速度、场景、时隙、UE 逐条对齐。", "",
        "## 一致性核验", "",
        f"- 640 个键完全配对且唯一；team/factual 速率最大差 **{max(factual_errors):.3e} Mbps**。",
        f"- 两文件的 oracle gain 最大差 **{max(oracle_errors):.3e} Mbps**。",
        f"- `within_mode_gain + additional_mode_gain` 与 `oracle_gain` 最大闭合误差 "
        f"**{max(decomposition_errors):.3e} Mbps**。",
        "- `within_mode_gain` 为保持当前模式、只改变 Top-L 簇大小的逐焦点真实信道收益上界；"
        "`additional_mode_gain` 为进一步切换到另一模式（JT/CB/NC）的追加上界；二者均以固定贪心轨迹的"
        "事后真实 CSI 评分得到。", "",
        "## 四档速度汇总（场景为独立重抽样单位）", "",
        "均值为每个场景 20 个焦点观测先取场景均值、再对 8 个场景做 bootstrap 的均值；"
        "区间为场景层面的 95% CI，不把 20 个焦点观测当作独立场景。", "",
        "| 速度 m/s | within-mode 上界 Mbps [95% CI] | additional-mode 上界 Mbps [95% CI] | oracle 上界 Mbps [95% CI] | joint 并列率 [95% CI] | mode 并列率 [95% CI] |",
        "|---:|---|---|---|---|---|",
    ]
    for row in speed_rows:
        lines.append(
            f"| {row['speed']} | {row['within_mean']:+.2f} {ci_text(row['within_ci'])} | "
            f"{row['additional_mean']:+.2f} {ci_text(row['additional_ci'])} | "
            f"{row['oracle_mean']:+.2f} {ci_text(row['oracle_ci'])} | "
            f"{100 * row['tie_rate']:.1f}% {ci_text([100 * x for x in row['tie_ci']])} | "
            f"{100 * row['mode_tie_rate']:.1f}% {ci_text([100 * x for x in row['mode_tie_ci']])} |")
    lines.extend([
        "", "## 逐场景（四档速度）", "",
        "表中为场景均值，每个均值包含 20 次焦点观测。", "",
        "| 速度 | 场景 | n | within Mbps | additional Mbps | oracle Mbps | joint 并列率 | mode 并列率 |",
        "|---:|---:|---:|---|---|---|---|---|",
    ])
    for row in scene_rows:
        lines.append(
            f"| {row['speed']} | {row['scene']} | {row['n']} | "
            f"{row['within_mean']:+.2f} | {row['additional_mean']:+.2f} | "
            f"{row['oracle_mean']:+.2f} | {100 * row['tie_rate']:.1f}% | "
            f"{100 * row['mode_tie_rate']:.1f}% |")
    lines.extend([
        "", "## 解释边界", "",
        "- 这是**事后、逐焦点、单步**的 realized-CSI 上界诊断：使用固定贪心轨迹和已实现真实信道评分，"
        "仅用于定位 mode/size 的可改进空间。",
        "- **不能直接用作在线决策规则**：在线策略没有未来真实信道，且该上界是单步反事实评分，"
        "不能保证部署后可实现。",
        "- **不是整体系统增益估计**：逐个焦点上界不可相加，也不等于整条轨迹或全部 UE 的团队增益；"
        "并列率只是评分并列的比例，不代表策略可执行性。",
        "- 所有置信区间均按完整场景重抽样。",
        "",
        r"复现命令：`.\.venv\Scripts\python.exe .\scripts\report_mode_size_headroom.py`", "",
    ])
    (HEADROOM / "report.md").write_text("\n".join(lines), encoding="utf8")


def main() -> int:
    try:
        records, registration = load_and_validate()
        scene_rows, speed_rows = summarize(records)
        # Recompute the exact validation errors for the report.
        factual_errors, oracle_errors, decomposition_errors = [], [], []
        head = {key_of(row): row for row in read_csv(HEADROOM / "slots.csv", HEADROOM_FIELDS)}
        prefix = {key_of(row): row for row in read_csv(PREFIX / "slots.csv", PREFIX_FIELDS)}
        for key, row in head.items():
            factual_errors.append(abs(float(row["factual_mbps"]) - float(prefix[key]["factual_mbps"])))
            oracle_errors.append(abs(float(row["oracle_gain"]) - float(prefix[key]["greedy_oracle_gain"])))
            decomposition_errors.append(abs(float(row["within_mode_gain"]) + float(row["additional_mode_gain"])
                                            - float(row["oracle_gain"])))
        write_report(registration, records, scene_rows, speed_rows,
                     factual_errors, oracle_errors, decomposition_errors)
        print(f"wrote {HEADROOM / 'report.md'}")
        return 0
    except ReportError as error:
        print(f"[mode-size-headroom] ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
