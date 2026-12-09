"""Report paired closed-loop outcomes and equal-count within-slot action substitutions."""
import argparse
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from run_mobile_study import read,write
from scripts.report_paper_pairs import panel,compute
from scripts.train_paper_interference_feedback import PANEL


def interval(r,i):
    lo,hi=r["gain_ci95"][i]
    return f'{r["gain_mbps"][i]:+.2f} [{lo:.2f}, {hi:.2f}]'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    settings=read(a.folder/"registration.json")
    primary=read(a.folder/"paired.json")
    seeds=settings["seeds"]
    is_cal=seeds==[353,467]
    folder=PANEL
    if is_cal:
        calibration=ROOT/"analysis_outputs/paper_mobile/history_ablation_build/src/analysis_outputs/paper_mobile/matched_cal_20b895fc47"
        folder,=calibration.glob("mc_*_transformer_0")
    with (a.folder/"scenes.csv").open() as f:
        rows=list(csv.DictReader(f))
    records={(r["actor"],r["arm"],int(r["speed"]),int(r["train_seed"]),int(r["scenario"])):r for r in rows}
    if len(records)!=len(rows) or len(rows)!=(384 if is_cal else 256):
        raise ValueError("Incomplete or duplicated trajectories")
    source=panel(folder,"transformer")
    factual,shadow={},{}
    for (v,s),e in source.items():
        if s not in seeds:
            raise ValueError("Unexpected training seed")
        measured,substituted=[],[]
        for t in e["scenarios"]:
            r=records["transformer","disjoint",v,s,t["scenario_seed"]]
            if r["digest"]!=t["initial_state_digest"] or int(r["changed"])>int(r["proposed"]):
                raise ValueError("Digest or switch count mismatch")
            rate=float(r["rate_mbps"])
            measured.append(t|{"sum_rate_mbps":rate})
            substituted.append(t|{"sum_rate_mbps":rate-float(r["same_state_disjoint_minus_ranked_mbps"])})
        for method,scenes in ((factual,measured),(shadow,substituted)):
            method[v,s]=e|{"scenarios":scenes,"sum_rate_mbps":np.mean([t["sum_rate_mbps"] for t in scenes])}
    effect=compute(factual,shadow)[0]
    np.testing.assert_allclose(effect["treatment_mbps"],primary["ranked_tf"]["treatment_mbps"])
    write(a.folder/"same-state.json",effect)
    lines=["# 限制共享 AP 的 UE 同时改变动作","",
           "先按各 UE 相对固定动作的预计吞吐收益排序，再依次保留服务或保护 AP 集合互不重叠的改动。"
           "对照在自己的决策状态上计算同样的名额 K，直接选分数最高的 K 个 UE。"
           "两条闭环轨迹可以随动作分叉。另在互斥策略的每个已完成时隙，固定相同的真实信道和状态，"
           "回放恰好 K 个最高分 UE 的动作，用于单独估计选择哪些 UE 带来的当步差异。","",
           "|速度 m/s|Transformer Mbps|相对 MLP，Mbps [95% 区间]|相对全部调整|相对最高分 K 人，闭环|相对最高分 K 人，同状态|候选 / 保留 UE 数每步|",
           "|---:|---:|---:|---:|---:|---:|---:|"]
    for i,v in enumerate(effect["speeds"]):
        group=[r for r in rows if r["actor"]=="transformer" and r["arm"]=="disjoint" and int(r["speed"])==v]
        candidates=np.mean([int(r["proposed"])/200 for r in group])
        selected=np.mean([int(r["changed"])/200 for r in group])
        lines.append(f'|{v}|{effect["treatment_mbps"][i]:.2f}|{interval(primary["matched_mlp"],i)}|'
                     f'{interval(primary["unrestricted_tf"],i)}|{interval(primary["ranked_tf"],i)}|'
                     f'{interval(effect,i)}|{candidates:.2f} / {selected:.2f}|')
    lines+=["",f'训练种子 {seeds}，配对场景 {settings["scenarios"][0]}–{settings["scenarios"][-1]}，每轨 200 步、100 秒。'
            "计算区间时分别对种子与场景进行配对重抽样。"]
    (a.folder/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
