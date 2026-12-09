"""Tabulate matched comparisons for full-backbone and re-centered PPO policies."""
import csv
import json
import zipfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from run_mobile_study import write
from evaluate_iicms import canonical_env_config
from scripts.report_paper_pairs import compute

BASE = ROOT / "reports/paper-mobile/development"


def panel_from_rows(folder, actor):
    with (BASE / folder / "scenes.csv").open() as stream:
        rows = {(int(r["speed"]),int(r["train_seed"]),int(r["scenario"])):r
                for r in csv.DictReader(stream) if r["actor"] == actor and r.get("sequential","1") == "1"}
    if len(rows) != 64:
        raise ValueError(f"Incomplete {actor} panel in {folder}")
    cells = {}
    for speed in (0,5,15,30):
        for seed in (137,251):
            tag = f"v{speed}_{actor}_s{seed}"
            with zipfile.ZipFile(BASE / "sequential-credit/policies.zip") as bundle:
                stored = json.loads(bundle.read(f"config/{tag}.json"))
            cfg = stored["config"]
            if ([s["scenario_seed"] for s in stored["scenarios"]] != list(range(90500,90508))
                    or cfg["seed"] != seed or cfg["ue_speed"] != speed or cfg["paper_actor"] != actor):
                raise ValueError("Unexpected validation panel")
            # All these interventions share the simulator configured in this archive.
            e = dict(config=stored["config"], scenarios=stored["scenarios"], horizon=cfg["episode_length"],
                     objective_seconds=cfg["slot_dt"]*cfg["episode_length"], evaluation_phase="validation",
                     evaluation_seeds=[s["scenario_seed"] for s in stored["scenarios"]],
                     evaluation_protocol={"environment_config":canonical_env_config(stored["config"])})
            scenes = []
            for scene in e["scenarios"]:
                row = rows[speed,seed,scene["scenario_seed"]]
                if row["digest"] != scene["initial_state_digest"]:
                    raise ValueError("Scenario mismatch")
                scenes.append(scene | {"sum_rate_mbps":float(row["rate_mbps"])})
            cells[speed,seed] = e | {"scenarios":scenes, "sum_rate_mbps":np.mean([s["sum_rate_mbps"] for s in scenes])}
    return cells


def plot_results():
    import matplotlib.pyplot as plt
    labels = {"sequential-credit":"Decoder only", "sequential-backbone":"Full actor",
              "sequential-recenter":"Center after training", "sequential-centered-updates":"Center during training"}
    fig, axes = plt.subplots(1, 2, figsize=(9.4,3.7),layout="constrained")
    for name, label in labels.items():
        if name == "sequential-credit":
            results = json.loads((BASE/name/"paired.json").read_text())
            results["initial"] = results["initial_tf"]
        else:
            results = json.loads((BASE/name/"attribution.json").read_text())
        for ax, key in zip(axes, ("matched_mlp", "initial")):
            r = results[key]
            values = np.array(r["gain_mbps"])
            limits = np.array(r["gain_ci95"])
            ax.plot(r["speeds"], values, "o-", markersize=4, label=label)
            ax.fill_between(r["speeds"], limits[:,0], limits[:,1], alpha=.10)
    axes[0].set_title("Transformer minus matched MLP")
    axes[1].set_title("Transformer change from initial policy")
    for ax in axes:
        ax.axhline(0, color=".4", lw=.8, ls="--")
        ax.set_xticks([0,5,15,30])
        ax.set_xlabel("UE speed (m/s)")
        ax.set_ylabel("Paired gain (Mbps)")
        ax.grid(axis="y",alpha=.2)
    axes[1].legend(fontsize=8,loc="lower left")
    fig.savefig(BASE/"sequential-centered-updates"/"policy-updates.pdf")
    plt.close(fig)


def main(stages):
    titles = {"sequential-backbone":"更新整个 Actor", "sequential-recenter":"在训练集重新估计动作分数中心",
              "sequential-centered-updates":"在 PPO 更新中扣除平均动作分数的漂移"}
    for stage in stages:
        tf = panel_from_rows(stage,"transformer")
        references = {name:panel_from_rows(folder,who) for name,folder,who in (
            ("matched_mlp",stage,"track_mlp"), ("frozen_encoder","sequential-credit","transformer"),
            ("initial","sequential-decoder","transformer"))}
        paper_cells = json.loads((BASE/"paper-validation-reference.json").read_text())
        references["paper"] = {(e["config"]["ue_speed"],e["config"]["seed"]):e for e in paper_cells}
        if stage != "sequential-backbone":
            references["original_center"] = panel_from_rows("sequential-backbone","transformer")
        results = {label:compute(tf,other)[0] for label,other in references.items()}
        write(BASE/stage/"attribution.json", results)
        lines = ["# " + titles[stage], "",
                 "每种模型追加训练 1,600 步，评估使用开发池的 2 个训练种子、8 个场景和每场 200 个连续决策。两种 Actor 的无线评分、训练标签与计算预算相同。更新整个 Actor 时使用 0.0001 学习率，顺序解码器的 180 个新增参数使用 0.001 学习率。初始模型使用 9,600 步 PPO，其训练成本与追加训练后不同。历史无线标签另有仿真成本。", ""]
        if stage == "sequential-recenter":
            lines.extend(["冻结全部权重，只用教师训练场景 410000–410015 的记录计算更新后九个动作分数的均值。在部署时减去该均值，分离对输入状态的响应与动作偏置的整体漂移。", ""])
        if stage == "sequential-centered-updates":
            lines.extend(["从每个教师训练场景固定抽取 16 个观测，合计 256 个。在每次梯度更新中，扣除模型在这些训练观测上的平均动作分数变化，并在部署和下一次采样时使用相应的中心。两种 Actor 使用同一个样本集合。", ""])
        lines.extend(["| 对照，Transformer 减去参考（Mbps） | 0 m/s | 5 m/s | 15 m/s | 30 m/s |", "|---|---:|---:|---:|---:|"])
        labels = dict(paper="论文 MAPPO（9,600 步）", matched_mlp="同组 MLP", frozen_encoder="仅更新顺序解码器的 Transformer", initial="追加训练前的 Transformer", original_center="沿用初始分数中心的 Transformer")
        for label,r in results.items():
            values = [f"{x:+.2f} [{lo:+.2f}, {hi:+.2f}]" for x,(lo,hi) in zip(r["gain_mbps"],r["gain_ci95"])]
            lines.append("| " + " | ".join([labels[label]] + values) + " |")
        lines.extend(["", "括号为训练种子和场景配对的 95% 区间。[统计明细](attribution.json) · [逐场结果](scenes.csv)", ""])
        (BASE/stage/"report.md").write_text("\n".join(lines), encoding="utf8")
        print(stage, results["matched_mlp"]["gain_mbps"])
    if len(stages) == 3:
        plot_results()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stages", nargs="*", default=["sequential-backbone","sequential-recenter","sequential-centered-updates"])
    main(p.parse_args().stages)
