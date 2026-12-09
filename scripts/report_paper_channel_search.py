"""Summarize the complete central planner panel using paired scene-level resampling."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_mobile_study import read,write


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    reg=read(args.panel/"registration.json")
    speeds=(0,5,15,30)
    scenes=reg["scenes"]
    if reg["steps"]!=200 or scenes!=list(range(90500,90508)) or reg["samples"]!=8:
        raise ValueError("Unexpected development planner settings")
    with (args.panel/"scenes.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    cells={(int(float(r["speed"])),int(r["scenario"])):r for r in rows}
    if len(rows)!=32 or set(cells)!={(v,s) for v in speeds for s in scenes}:
        raise ValueError("Incomplete or duplicate trajectories")
    names=("NC",*(f"{m}_L{i}" for m in ("CB","JT") for i in range(2,6)))
    for r in rows:
        assert sum(int(r[k]) for k in names)==6000
        np.testing.assert_allclose(float(r["planner_mbps"])-float(r["fixed_mbps"]),float(r["gain_mbps"]),atol=1e-9)
    def matrix(key):
        return np.array([[float(cells[v,s][key]) for s in scenes] for v in speeds])
    delta=matrix("gain_mbps")
    idx=np.random.default_rng(811).integers(8,size=(10000,8))
    samples=delta[:,idx].mean(-1)
    low,high=np.percentile(samples,[2.5,97.5],axis=1)
    stats=[]
    for i,v in enumerate(speeds):
        stats.append(dict(speed=v,anchor=reg["initial_anchors"][str(v)],fixed_mbps=matrix("fixed_mbps")[i].mean(),
            planner_mbps=matrix("planner_mbps")[i].mean(),gain_mbps=delta[i].mean(),lower=low[i],upper=high[i],
            gain_percent=100*delta[i].mean()/matrix("fixed_mbps")[i].mean(),
            mean_decision_ms=1000*matrix("mean_decision_s")[i].mean(),
            on_time_fraction=matrix("within_500ms")[i].sum()/1600,positive_scenes=int((delta[i]>0).sum())))
    write(args.out/"summary.json",dict(rows=stats,seeds=scenes,scored_profiles_per_decision=271,
          synthetic_channels_per_profile=8,method="prior to each action sample from arrived gain/rho; one centralized coordinate sweep; throughput excludes search latency"))
    with (args.out/"scenes.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines=["# 因果联合搜索的 100 秒开发轨迹","",
        "每档 8 个开发场景，各连续 200 步。对照使用该档在校准集选定的固定动作。"
        "每次仅用当前已到达的大尺度增益、相关系数和已配置的容量，独立采样 8 对信道。"
        "全部 UE 的 9 种动作各做一轮坐标搜索。所有策略执行相同的快层预编码和实际交付结算。","",
        "| 速度 (m/s) | 固定动作 | 固定 Mbps | 搜索 Mbps | 配对增益 Mbps [95% 区间] | 平均决策 ms | 500 ms 内完成 |",
        "|---:|---|---:|---:|---:|---:|---:|"]
    for r in stats:
        lines.append(f'| {r["speed"]} | {r["anchor"]} | {r["fixed_mbps"]:.2f} | {r["planner_mbps"]:.2f} | '
                     f'{r["gain_mbps"]:+.2f} [{r["lower"]:.2f}, {r["upper"]:.2f}] | '
                     f'{r["mean_decision_ms"]:.0f} | {100*r["on_time_fraction"]:.1f}% |')
    lines.extend(["","区间按场景配对重抽样。吞吐统计采用每步选出的动作，另行记录超出 500 ms 的决策。"
        "搜索使用集中式报告，单次评分 271 个配置，耗时包含数值复核。该实验用于估计因果策略从报告中能获得的收益。"])
    (args.out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
