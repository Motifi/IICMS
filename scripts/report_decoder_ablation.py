"""Compare the saved raw actor and sequential policy on identical trajectories."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.export_sequential_confirmation import SEEDS, SPEEDS, read_json, validate_cell
from scripts.report_paper_pairs import compute


def compare(run, actor):
    raw, decoded = {}, {}
    for v in SPEEDS:
        for s in SEEDS:
            label = f"{actor}_s{s}"
            key = (v, s)
            raw[key] = read_json(run / "base" / f"v{v}" / label / "evaluation.json")
            decoded[key] = read_json(run / "decoded" / f"v{v}" / f"{label}.json")
            for panel in (raw, decoded):
                validate_cell(panel[key], v, s, actor, "test", label)
            if any(raw[key][field] != decoded[key][field] for field in ("run_dir", "config")):
                raise ValueError(f"Checkpoint differs at {key} for {actor}")
    return compute(decoded, raw)


def report(run, out):
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# 同一检查点的解码器消融", "",
             "探索性分析。沿用已冻结模型的独立测试记录，每个训练种子、场景和速度分别配对。"
             "原始策略直接取 Actor 的确定性动作。顺序策略另用训练集拟合的无线分数、"
             "预设起始动作和随机 UE 顺序，后续 UE 的决策考虑先前选择造成的 AP 负载变化。"
             "差值包含这组改动的合计影响。",
             "", "| Actor | 速度 (m/s) | 原始 Mbps | 顺序 Mbps | 增量 Mbps [配对 95% 区间] |",
             "|---|---:|---:|---:|---:|"]
    records = []
    for actor in ("track_mlp", "transformer"):
        stats, rows = compare(run, actor)
        records.extend(dict(actor=actor, **row) for row in rows)
        for i, speed in enumerate(SPEEDS):
            lo, hi = stats["gain_ci95"][i]
            lines.append(f"| {actor} | {speed} | {stats['reference_mbps'][i]:.2f} | "
                         f"{stats['treatment_mbps'][i]:.2f} | {stats['gain_mbps'][i]:+.2f} "
                         f"[{lo:+.2f}, {hi:+.2f}] |")
    with (out / "decoder-ablation-scenes.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out / "decoder-ablation.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.out)
