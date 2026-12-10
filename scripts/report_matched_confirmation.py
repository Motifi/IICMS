"""Render the frozen blind comparison after all policies and baselines have finished."""
import argparse
import csv
from math import comb
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_mobile_study import read

LABEL = {"original":"Paper MAPPO", "track_mlp":"Matched MLP",
         "transformer":"AP-track Transformer", "heuristic":"Calibrated baseline"}


def interval(lo_hi):
    return f"[{lo_hi[0]:.2f}, {lo_hi[1]:.2f}]"


def seed_slope_diagnostic(summary):
    """Signs conditional on these evaluation scenarios; each training seed contributes once."""
    speeds=summary["speeds"]
    centered=np.asarray(speeds)-np.mean(speeds)
    weights=centered/(centered@centered)
    rows=summary["paired_scenes"]
    slopes=[]
    for seed in summary["training_seeds"]:
        by_speed=[]
        for v in speeds:
            scenes={r["scenario"]:r["gain"] for r in rows if r["train_seed"]==seed and r["speed"]==v}
            if sorted(scenes)!=sorted(summary["scenario_seeds"]):
                raise ValueError("Incomplete scenario block for trend diagnostic")
            by_speed.append(np.mean(list(scenes.values())))
        slopes.append(float(weights @ (np.asarray(by_speed)-by_speed[0])))
    pos=sum(v>1e-10 for v in slopes)
    neg=sum(v< -1e-10 for v in slopes)
    n=pos+neg
    probability=sum(comb(n,i) for i in range(pos,n+1))/2**n if n else None
    return slopes,pos,neg,probability


def render(panel):
    freeze = read(panel/"freeze.json")
    speeds = freeze["speeds"]
    seeds = freeze["train_seeds"]
    scenarios = freeze["scenarios"]
    contrasts = {}
    for target, control in (("transformer","original"),("transformer","track_mlp"),
                            ("transformer","heuristic"),("track_mlp","heuristic"),("original","heuristic")):
        s = read(panel/f"{target}_minus_{control}.json")
        if (s["phase"]!="test" or s["scenario_seeds"]!=scenarios or s["training_seeds"]!=seeds
                or s["speeds"]!=speeds or len(s["paired_scenes"])!=len(speeds)*len(seeds)*len(scenarios)):
            raise ValueError(f"Incomplete frozen contrast: {target} versus {control}")
        contrasts[target,control] = s
    rates = {k:contrasts["transformer",k]["reference_mbps"] for k in ("original","track_mlp","heuristic")}
    rates["transformer"] = contrasts["transformer","original"]["treatment_mbps"]
    fig,(left,right) = plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for key,y in rates.items():
        left.plot(speeds,y,marker="o",label=LABEL[key])
    left.set_ylabel("Delivered system sum rate (Mbps)")
    left.legend(fontsize=8)
    for offset,control in ((-.35,"original"),(.35,"track_mlp")):
        s=contrasts["transformer",control]
        lo,hi=np.asarray(s["gain_ci95"]).T
        x=np.asarray(speeds)+offset
        line,=right.plot(x,s["gain_mbps"],marker="o",label=f"vs {LABEL[control]}")
        right.vlines(x,lo,hi,color=line.get_color())
    right.axhline(0,color=".4",lw=.8)
    right.set_ylabel("Paired Transformer gain (Mbps), 95% CI")
    right.legend(fontsize=8)
    for ax in (left,right):
        ax.set_xlabel("UE speed (m/s)")
        ax.set_xticks(speeds)
    fig.savefig(panel/"sum-rate-and-gain.png",dpi=200)
    fig.savefig(panel/"sum-rate-and-gain.pdf")
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout="constrained")
    for v,ax in zip(speeds,axes.flat,strict=True):
        for actor in ("original","track_mlp","transformer"):
            trajectories=[]
            for seed in seeds:
                files=list(panel.glob(f"final_*_{actor}/v{v}/{actor}_s{seed}/evaluation.json"))
                if len(files)!=1:
                    raise ValueError(f"Missing training curve location for {actor}, {v}, {seed}")
                e=read(files[0])
                with (Path(e["run_dir"])/"logs/curve.csv").open(encoding="utf-8-sig") as f:
                    rows=list(csv.DictReader(f))
                x=[int(r["environment_steps"]) for r in rows]
                if x!=list(range(400,freeze["steps"]+1,400)):
                    raise ValueError("Nonmatching training-step grid")
                trajectories.append([float(r["sum_rate_mbps"]) for r in rows])
            y=np.asarray(trajectories)
            line,=ax.plot(x,y.mean(0),label=LABEL[actor])
            ax.fill_between(x,y.min(0),y.max(0),color=line.get_color(),alpha=.1)
        ax.set(title=f"{v} m/s",xlabel="Training environment steps",ylabel="Rollout sum rate (Mbps)")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Training mean and range across independent training seeds")
    fig.savefig(panel/"training-curves.png",dpi=180)
    plt.close(fig)

    lines=["# 独立场景测试", "",
           f"每档速度使用 {len(seeds)} 个独立训练种子和 {len(scenarios)} 条配对轨迹。每条轨迹连续 200 步，"
           f"累计 100 秒。训练预算为 {freeze['steps']:,} 个环境步。主指标为实际交付、JT 去重后的系统 Sum Rate。",
           "", "|速度 (m/s)|论文 MAPPO|匹配 MLP|Transformer|校准基线|基线策略|",
           "|---:|---:|---:|---:|---:|---|"]
    for i,v in enumerate(speeds):
        h=freeze["baseline"][str(v)]
        lines.append(f"|{v}|"+ "|".join(f"{rates[k][i]:.2f}" for k in ("original","track_mlp","transformer","heuristic"))
                     +f"|{h['args']}|")
    s0=contrasts["transformer","track_mlp"]
    m0=contrasts["track_mlp","heuristic"]
    ordered=s0["gain_mbps"][0]>0 and m0["gain_mbps"][0]>0
    both_intervals_positive=min(s0["gain_ci95"][0][0],m0["gain_ci95"][0][0])>0
    lines.extend(["","## 静止排序","",f"静止时 Transformer − 匹配 MLP 为 {s0['gain_mbps'][0]:+.2f} Mbps，"
          f"配对 95% 区间 {interval(s0['gain_ci95'][0])}。匹配 MLP − 校准基线为 {m0['gain_mbps'][0]:+.2f} Mbps，"
          f"区间 {interval(m0['gain_ci95'][0])}。预设严格排序的样本均值{'成立' if ordered else '未成立'}。"
          f"两项边际区间{'均高于零' if both_intervals_positive else '未同时高于零'}。"])
    for (target,control),s in contrasts.items():
        lines.extend(["",f"## {LABEL[target]} − {LABEL[control]}","",
           "|速度 (m/s)|Δ Mbps|配对 95% 区间|相对差 %|相对差 95% 区间 (%)|",
           "|---:|---:|---:|---:|---:|"])
        for i,v in enumerate(speeds):
            lines.append(f"|{v}|{s['gain_mbps'][i]:+.2f}|{interval(s['gain_ci95'][i])}|"
                         f"{s['gain_percent'][i]:+.2f}|{interval(s['gain_percent_ci95'][i])}|")
        lines.extend(["",f"速度斜率为 {s['slope']:+.2f} Mbps/(m/s)，配对 95% 区间 {interval(s['slope_ci95'])}。",
                      "", "|相邻速度 (m/s)|Δ 变化 (Mbps)|同时 95% 区间（Bonferroni）|","|---|---:|---:|"])
        for i,diff in enumerate(s["adjacent_mbps"]):
            lines.append(f"|{speeds[i]} → {speeds[i+1]}|{diff:+.2f}|{interval(s['adjacent_familywise_ci95'][i])}|")
        if target=="transformer" and control in ("original","track_mlp"):
            increasing=all(x>0 for x in s["adjacent_mbps"])
            significant=all(lo>0 for lo,_ in s["adjacent_familywise_ci95"])
            slope_support=("支持正斜率" if s["slope_ci95"][0]>0 else
                           "支持负斜率" if s["slope_ci95"][1]<0 else "未区分正负斜率")
            lines.extend(["",f"该对照的样本增益{'逐档严格递增' if increasing else '未逐档严格递增'}。"
                f"整体区间{slope_support}。相邻速度的同时区间{'全部高于零' if significant else '未全部高于零'}。"])
            slopes,pos,neg,p=seed_slope_diagnostic(s)
            lines.extend(["",f"固定这组测试场景后，按登记顺序的训练种子斜率为 "
                + "、".join(f"{value:+.2f}" for value in slopes) + " Mbps/(m/s)。"
                + f"其中 {pos} 个为正、{neg} 个为负、{len(slopes)-pos-neg} 个持平。"
                + (f"排除持平后，以正负等概率为零假设，单侧精确符号检验 p = {p:.4f}。"
                   if p is not None else "所有种子持平，符号检验没有可用的非零对比。")])
        worst=min(s["paired_scenes"],key=lambda r:r["gain"])
        nonpositive=sum(r["gain"]<=0 for r in s["paired_scenes"])
        lines.extend(["",f"{nonpositive}/{len(s['paired_scenes'])} 个配对结果持平或下降。最低增益为 "
            f"{worst['gain']:+.2f} Mbps，速度 {worst['speed']} m/s，训练种子 {worst['train_seed']}，场景 {worst['scenario']}。"])
    (panel/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    render(p.parse_args().panel)
