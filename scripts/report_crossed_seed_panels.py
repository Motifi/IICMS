"""Report paired architecture gains when training seeds and validation scenes are fully crossed."""
import csv
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[1]/"reports/paper-mobile/development/crossed-seed-scenes"
SPEEDS=(0,5,15,30)
SEEDS=(137,251,353,467)
SCENES=tuple(range(90500,90508))+tuple(range(90600,90608))


def main():
    summary=json.loads((OUT/"summary.json").read_text())
    with (OUT/"scenes.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    rates={(int(r["speed"]),int(r["train_seed"]),int(r["scenario"]),r["actor"]):float(r["rate_mbps"]) for r in rows}
    if len(rows)!=len(rates) or len(rates)!=512 or summary["diagonal_count"]!=256:
        raise ValueError("Incomplete crossed panel")
    delta=np.array([[[rates[v,s,x,"transformer"]-rates[v,s,x,"track_mlp"] for x in SCENES]
                     for s in SEEDS] for v in SPEEDS])
    aggregate=summary["contrasts"]["all_all"]
    np.testing.assert_allclose(delta.mean((1,2)),aggregate["gain_mbps"],atol=1e-9)
    centered=np.array(SPEEDS)-np.mean(SPEEDS)
    slope=(centered/(centered@centered))@delta.mean(2)
    # Pool comparisons resample within each original pool. Use common indices for
    # contrasts sharing seed or scene identities, but independent draws between pools.
    rng=np.random.default_rng(1913)
    seeds=np.concatenate([rng.integers(0,2,(10000,2)),rng.integers(2,4,(10000,2))],axis=1)
    scenes=np.concatenate([rng.integers(0,8,(10000,8)),rng.integers(8,16,(10000,8))],axis=1)
    sampled=delta[:,seeds[:,:,None],scenes[:,None,:]]
    effects=[]
    for label,obs,draw in (
        ("training",delta[:,2:].mean((1,2))-delta[:,:2].mean((1,2)),
         sampled[:,:,2:,:].mean((2,3))-sampled[:,:,:2,:].mean((2,3))),
        ("scene",delta[:,:,8:].mean((1,2))-delta[:,:,:8].mean((1,2)),
         sampled[:,:,:,8:].mean((2,3))-sampled[:,:,:,:8].mean((2,3)))):
        ci=np.percentile(draw,[2.5,97.5],axis=1)
        for i,speed in enumerate(SPEEDS):
            effects.append(dict(group=label,speed=speed,difference=obs[i],lower=ci[0,i],upper=ci[1,i]))
    with (OUT/"pool-effects.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(effects[0]))
        writer.writeheader()
        writer.writerows(effects)
    lines=["# 训练种子与开发场景的交叉复验","",
           "固定已训练的初始顺序解码策略。四个训练种子各自在两个开发场景组运行，每组八条 100 秒轨迹。原先分别发表的两个组合逐条重放，同时补齐交叉组合，两个 Actor 共 512 条轨迹。两组场景都已用于开发。","",
           "|速度 (m/s)|Transformer (Mbps)|匹配 MLP (Mbps)|差值及配对 95% 区间 (Mbps)|相对增益|",
           "|---:|---:|---:|---:|---:|"]
    for i,v in enumerate(SPEEDS):
        lo,hi=aggregate["gain_ci95"][i]
        lines.append(f"|{v}|{aggregate['treatment_mbps'][i]:.2f}|{aggregate['reference_mbps'][i]:.2f}|"
                     f"{aggregate['gain_mbps'][i]:+.2f} [{lo:+.2f}, {hi:+.2f}]|{aggregate['gain_percent'][i]:+.2f}%|")
    lo,hi=aggregate["slope_ci95"]
    lines.extend(["",f"整体斜率 {aggregate['slope']:+.3f} [{lo:+.3f}, {hi:+.3f}] Mbps/(m/s)。按训练种子 137、251、353、467 分别固定模型，在相同 16 个场景上得到的斜率依次为 "+ "、".join(f"{s:+.3f}" for s in slope)+"。",
                  "", "|相邻速度 (m/s)|增益变化及同时 95% 区间 (Mbps)|","|---|---:|"])
    for i,(a,b) in enumerate(zip(SPEEDS,SPEEDS[1:])):
        lo,hi=aggregate["adjacent_familywise_ci95"][i]
        lines.append(f"|{a} → {b}|{aggregate['adjacent_mbps'][i]:+.2f} [{lo:+.2f}, {hi:+.2f}]|")
    lines.extend(["","## 固定一项后改变另一项","",
        "训练组差是固定同样 16 个场景后，训练种子 353/467 相对 137/251 的架构增益变化。场景组差是固定同样四个训练种子后，90600–90607 相对 90500–90507 的变化。每组内重抽训练种子和整条场景，重用相同身份对应的抽样索引。每训练组只有两个种子。","",
        "|速度|训练组差及 95% 区间 (Mbps)|场景组差及 95% 区间 (Mbps)|","|---:|---:|---:|"])
    for v in SPEEDS:
        values=[f"{r['difference']:+.2f} [{r['lower']:+.2f}, {r['upper']:+.2f}]" for r in effects if r["speed"]==v]
        lines.append("|"+"|".join([str(v)]+values)+"|")
    lines.extend(["",f"原有 256 条轨迹的最大吞吐差 {summary['max_replay_error_mbps']:.2g} Mbps，偏离固定动作的次数全部一致。",
                  "", "复现命令为 `python scripts/cross_sequential_seed_panels.py` 和 `python scripts/report_crossed_seed_panels.py`。[逐场交付率](scenes.csv) · [全部配对区间](summary.json)"])
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
