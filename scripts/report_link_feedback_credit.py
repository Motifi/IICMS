"""Summarize the matched feedback ablation over the eight diagnostic scenes."""
import csv
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[1]/"reports/paper-mobile/development/link-feedback-credit"


def main():
    with (BASE/"scenes.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    samples={(int(r["speed"]),int(r["frames"]),int(r["scene"])):float(r["gain_mbps"]) for r in rows}
    if len(rows)!=96 or len(samples)!=96 or any(int(r["queries"])!=80 for r in rows):
        raise ValueError("Expected 4 speeds, 3 interventions and 8 paired scene means")
    picks=np.random.default_rng(811).integers(8,size=(10000,8))
    results=[]
    for v in (0,5,15,30):
        scores={f:np.array([samples[v,f,s] for s in range(451016,451024)]) for f in (0,1,4)}
        for treatment,reference in ((1,0),(4,0),(4,1)):
            delta=scores[treatment]-scores[reference]
            lo,hi=np.percentile(delta[picks].mean(1),[2.5,97.5])
            results.append(dict(speed=v,feedback_frames=treatment,reference_frames=reference,
                                treatment_gain_mbps=scores[treatment].mean(),reference_gain_mbps=scores[reference].mean(),
                                difference_mbps=delta.mean(),lower=lo,upper=hi))
    with (BASE/"summary.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    lines=["# 已到达的链路质量报告能否预测改选收益","",
           "每个速度分别用 16 个训练场景拟合动作收益，再在另 8 个场景诊断。三组使用相同的基础输入与学习目标，分别增加零帧、一帧或四帧已到达的信号、干扰、SINR、空口和交付速率、模式。基础输入已包含冻结的四帧 Transformer 分数，因此零帧指不添加链路质量报告。","",
           "| 速度 | 零帧改选收益 | 一帧改选收益 | 四帧改选收益 | 四帧减零帧及配对 95% 区间 |","|---:|---:|---:|---:|---:|"]
    for v in (0,5,15,30):
        one,four,_=[r for r in results if r["speed"]==v]
        lines.append(f"|{v}|{one['reference_gain_mbps']:+.2f}|{one['treatment_gain_mbps']:+.2f}|{four['treatment_gain_mbps']:+.2f}|{four['difference_mbps']:+.2f} [{four['lower']:+.2f}, {four['upper']:+.2f}]|")
    lines.extend(["","数值为焦点 UE 单次改选造成的实际系统速率差（Mbps）。每条轨迹先平均 80 次焦点观测，然后按场景配对重抽样。部署轨迹始终执行同一个初始 Transformer，其余选择只在执行后用同一个已实现信道评分。该消融只检验固定正则强度的线性预测器，训练种子只有一个。","",
                  "[逐场结果](scenes.csv) · [所有区间](summary.csv)"])
    (BASE/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
