"""Report actual trajectory rate and query cost for sparse causal re-ranking."""
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.report_sequential_backbone import panel_from_rows,BASE
from scripts.report_paper_pairs import compute
from run_mobile_study import write


def plot(out,sparse):
    import matplotlib.pyplot as plt
    greedy=json.loads((BASE/"greedy-prefix-credit/paired.json").read_text())
    initial=json.loads((BASE/"sequential-decoder/paired.json").read_text())
    fig,(rates,gains)=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    speed=[0,5,15,30]
    rates.plot(speed,sparse["paper_gap"]["reference_mbps"],"s--",label="Paper MAPPO",color="0.4")
    for name,matched in (("Initial",initial["matched_mlp"]),("Greedy training",greedy["matched_mlp"]),
                         ("Sparse online search",sparse["matched_gap"])):
        rates.plot(speed,matched["treatment_mbps"],"o-",ms=4,label=name)
        gains.plot(speed,matched["gain_mbps"],"o-",ms=4,label=name)
        ci=np.array(matched["gain_ci95"])
        gains.fill_between(speed,ci[:,0],ci[:,1],alpha=.11)
    rates.set_ylabel("Transformer or paper reference (Mbps)")
    gains.set_ylabel("Transformer minus matched MLP (Mbps)")
    gains.axhline(0,color=".4",lw=.8,ls="--")
    for ax in (rates,gains):
        ax.set_xlabel("UE speed (m/s)")
        ax.set_xticks(speed)
        ax.grid(axis="y",alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(out/"rate-and-gain.pdf")
    plt.close(fig)


def main():
    folder="sparse-causal-reranking"
    out=BASE/folder
    tf=panel_from_rows(folder,"transformer")
    mlp=panel_from_rows(folder,"track_mlp")
    base_tf=panel_from_rows("sequential-decoder","transformer")
    base_mlp=panel_from_rows("sequential-decoder","track_mlp")
    paper={(e["config"]["ue_speed"],e["config"]["seed"]):e
           for e in json.loads((BASE/"paper-validation-reference.json").read_text())}
    pairs={k:compute(a,b)[0] for k,a,b in (("transformer",tf,base_tf),("mlp",mlp,base_mlp),
                                            ("matched_gap",tf,mlp),("paper_gap",tf,paper))}
    with (out/"scenes.csv").open() as f:
        rows=list(csv.DictReader(f))
    cost=dict(total_queries=len(rows)*20,total_candidate_profile_draws=len(rows)*20*9*32,
              changed_slots=sum(int(r["changed_slots"]) for r in rows),
              late=sum(int(r["queries_over_slot"]) for r in rows),
              mean_query_ms=np.mean([float(r["mean_query_ms"]) for r in rows]),
              max_query_ms=max(float(r["max_query_ms"]) for r in rows))
    write(out/"summary.json",dict(contrasts=pairs,cost=cost))
    lines=["# 固定计算预算下的局部动作重选","","每条 100 秒轨迹的 200 次决策中，按预定时点选择 20 次，每次均匀抽一个 UE。利用已到达的大尺度增益与相关系数生成 32 对独立信道样本，对九个动作和对应的后续 UE 响应评分。两种 Actor 采用相同抽样和预算。打分只影响慢层动作，快层仍用公共实现。","",
        "| 速度 | Transformer 增量 | MLP 增量 | Transformer − 同预算 MLP | Transformer − 论文 MAPPO |",
        "|---:|---:|---:|---:|---:|"]
    for i,v in enumerate((0,5,15,30)):
        values=[]
        for r in pairs.values():
            lo,hi=r["gain_ci95"][i]
            values.append(f"{r['gain_mbps'][i]:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append("| "+" | ".join([str(v)]+values)+" |")
    lines.extend(["", "单位为 Mbps，区间按 2 个训练种子、8 个开发场景配对。前两列以对应 Actor 的未重选策略为参考。论文 MAPPO 沿用已登记的原计算预算。", "",
                  f"共 {cost['total_queries']} 次在线查询，{cost['changed_slots']} 次改变联合动作。查询平均耗时 {cost['mean_query_ms']:.2f} ms，最慢 {cost['max_query_ms']:.2f} ms，超过 500 ms 的有 {cost['late']} 次。吞吐统计按逻辑时隙，在本机测量查询用时。",
                  "", "[绝对差、相对差、整体斜率与相邻区间](summary.json) · [逐场数据](scenes.csv)",""])
    (out/"report.md").write_text("\n".join(lines),encoding="utf8")
    plot(out,pairs)
    print(cost)
    print({k:r["gain_mbps"] for k,r in pairs.items()})


if __name__=="__main__":
    main()
