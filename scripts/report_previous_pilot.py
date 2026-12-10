"""Pair the AP-local pilot ablation with the original 32-draw report-only probes."""
import csv
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]/"reports/paper-mobile/development"


def read_rows(folder):
    with (BASE/folder/"slots.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    result={tuple(int(r[k]) for k in ("speed","scene","step","ue")):r for r in rows}
    if len(rows)!=640 or len(result)!=640:
        raise ValueError(f"Incomplete or repeated focal probe in {folder}")
    return result


def main():
    rows=read_rows("offline-previous-pilot")
    reference=read_rows("prefix-channel-sampling")
    if rows.keys()!=reference.keys():
        raise ValueError("Unpaired probes")
    for key,r in rows.items():
        ref=reference[key]
        if int(r["action_32"])!=int(ref["action_32"]):
            raise ValueError("Base policy selected a different action")
        np.testing.assert_allclose([float(r[k]) for k in ("factual_mbps","marginal_gain","oracle_gain")],
                                   [float(ref[k]) for k in ("factual_mbps","realized_gain_32","oracle_gain")],atol=1e-7,rtol=0)
    picks=np.random.default_rng(811).integers(8,size=(10000,8))
    lines=["# 慢层观测中缺少多少上一时隙的导频信息","",
           "固定一组训练轨迹，比较三种对同一焦点用户九个候选动作的评分。第一种只使用慢层已经收到的报告。第二种额外获得各链路上一时隙导频的范数，第三种额外获得完整复向量。后二者是离线信息诊断，当前慢层报告不传这些量。","",
           "按仿真器的马尔可夫状态转移概率，为保留状态的模拟链路复用上次范数或向量，以当前大尺度增益重标定。对其余链路使用独立抽样。每种评分方式使用相同的 32 对随机信道和相同的后续 UE 响应。实际策略继续执行原有贪心动作，备选动作在事后用同一个实际信道评价。","",
           "|速度|仅慢层报告|加入导频范数|加入复向量|范数减报告 [95%]|向量减范数 [95%]|向量减报告 [95%]|",
           "|---:|---:|---:|---:|---:|---:|---:|"]
    stats=[]
    for v in (0,5,15,30):
        data=[]
        for scene in range(450008,450016):
            group=[r for (speed,s,_,_),r in rows.items() if speed==v and s==scene]
            if len(group)!=20:
                raise ValueError("Unbalanced training scene")
            data.append([np.mean([float(r[k]) for r in group]) for k in ("marginal_gain","norm_gain","vector_gain")])
        data=np.array(data)
        cells=[str(v)]+[f"{x:+.2f}" for x in data.mean(0)]
        for j,i in ((1,0),(2,1),(2,0)):
            delta=data[:,j]-data[:,i]
            lo,hi=np.percentile(delta[picks].mean(1),[2.5,97.5])
            cells.append(f"{delta.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
            stats.append(dict(speed=v,reference=("report","norm","vector")[i],treatment=("report","norm","vector")[j],
                              gain_mbps=delta.mean(),lower=lo,upper=hi))
        lines.append("|"+"|".join(cells)+"|")
    out=BASE/"offline-previous-pilot"
    with (out/"paired.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    lines.extend(["","单位是每次焦点改选的系统 Mbps。八个训练场景分别聚合后成组重抽样，只有一个策略训练种子；候选收益不等于整条轨迹的提升。",
                  "如向慢层传输全部 30 UE × 30 AP × 4 天线的历史导频，每报告需 3600 个复数，传输与时延成本尚未计入。","",
                  "复现命令为 `python scripts/diagnose_sequential_credit_ranking.py --previous-pilot` 和 `python scripts/report_previous_pilot.py`。[逐焦点结果](slots.csv)"])
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
