"""Pair the rate needed to preserve stationary advantage with achieved development rates."""
import csv
import json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]/"reports/paper-mobile/development"
SPEEDS=(0,5,15,30)
SEEDS=(137,251)
SCENES=tuple(range(90500,90508))


def main():
    with (BASE/"causal-planner/scenes.csv").open() as f:
        planner={(int(float(r["speed"])),int(r["scenario"])):r for r in csv.DictReader(f)}
    with (BASE/"sequential-centered-updates/scenes.csv").open() as f:
        seq={(int(r["speed"]),int(r["train_seed"]),int(r["scenario"]),r["actor"]):r for r in csv.DictReader(f)}
    paper={(int(e["config"]["ue_speed"]),e["config"]["seed"],r["scenario_seed"]):r
           for e in json.loads((BASE/"paper-validation-reference.json").read_text()) for r in e["scenarios"]}
    data=np.empty((4,2,8,4))
    for i,v in enumerate(SPEEDS):
        for j,seed in enumerate(SEEDS):
            for k,sid in enumerate(SCENES):
                t,m=(seq[v,seed,sid,a] for a in ("transformer","track_mlp"))
                p=paper[v,seed,sid]
                g=planner[v,sid]
                if len({t["digest"],m["digest"],g["initial_digest"],p["initial_state_digest"]})!=1:
                    raise ValueError("Unpaired radio scenario")
                data[i,j,k]=float(t["rate_mbps"]),float(m["rate_mbps"]),float(g["planner_mbps"]),p["sum_rate_mbps"]
    tf,mlp,greedy,ref=np.moveaxis(data,-1,0)
    rand=np.random.default_rng(811)
    it=rand.integers(2,size=(10000,2,1))
    isc=rand.integers(8,size=(10000,1,8))
    def measure(x):
        return (x.mean(),*np.percentile(x[it,isc].mean((1,2)),[2.5,97.5]))
    rows=[]
    for name,stationary,baseline in (("keep_tf_static_over_paper",tf[0],ref),
                                     ("beat_planner_static_over_paper",greedy[0],ref),
                                     ("keep_tf_static_over_mlp",tf[0],mlp)):
        for i,v in enumerate(SPEEDS):
            floor=baseline[i]+stationary-baseline[0]
            row=dict(condition=name,speed=v)
            for k,x in (("rate_floor",floor),("floor_minus_tf",floor-tf[i]),("floor_minus_planner",floor-greedy[i])):
                row[k],row[k+"_lower"],row[k+"_upper"]=measure(x)
            rows.append(row)
    out=BASE/"stationary-gain-requirement"
    out.mkdir(exist_ok=True)
    with (out/"requirements.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    lines=["# 保住静止增益需要多少移动吞吐","",
           "设固定对照在速度 v 的平均速率为 B(v)。若新模型维持指定的静止速率 S，且对该对照的绝对增益不随速度降低，则每档至少需要 B(v) + S − B(0)。严格递增还需超过该值。以下只计算由静止档施加的必要条件，仍须逐一检验相邻档。","",
           "| 对照和静止要求 | 速度 | 必需系统速率 (Mbps) | 与当前 Transformer 的缺口及配对 95% 区间 (Mbps) |",
           "|---|---:|---:|---:|"]
    names={"keep_tf_static_over_paper":"论文 MAPPO，维持当前 Transformer 静止速率",
           "beat_planner_static_over_paper":"论文 MAPPO，静止速率达到已定义因果贪心",
           "keep_tf_static_over_mlp":"匹配 MLP，维持当前 Transformer 静止速率"}
    for r in rows:
        if r["speed"]:
            lines.append(f"|{names[r['condition']]}|{r['speed']}|{r['rate_floor']:.2f}|{r['floor_minus_tf']:+.2f} [{r['floor_minus_tf_lower']:+.2f}, {r['floor_minus_tf_upper']:+.2f}]|")
    lines.extend(["","当前模型取已登记的训练时分数校正版本。因果贪心使用已到达报告和 8 对合成信道，对 30 个 UE 各搜索九个动作。百分位区间对同一批 2 个训练种子和 8 个场景联合重抽样，跨速度保持配对，贪心在同场景复用同一条真实结果。负缺口表示已有均值超过该项必要条件。条件值是开发面板上的代数推论，不能替代新方法的实测，也不能构成无线容量上界。","",
                  "[速率门槛与完整区间](requirements.csv) · [因果贪心](../causal-planner/report.md) · [当前策略](../sequential-centered-updates/report.md)"])
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
