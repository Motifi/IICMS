"""Plot measured long-horizon delivered sum rate, retaining each experiment's sampling units."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

BASE=Path(__file__).resolve().parents[1]/"reports/paper-mobile"
OUT=BASE/"figure-sweeps"
LABELS={"transformer":"MAPPO–Transformer","track_mlp":"MAPPO–MLP（匹配）","original":"论文 MAPPO",
        "CB_L5":"固定 CB（L=5）","JT_L2":"固定 JT（L=2）","NC":"固定 NC"}
STYLES={"transformer":("#166295","-","o",8,5),"track_mlp":("#D05A05","--","+",12,6),
        "original":("#303745","-","D",6,4),"CB_L5":("#169871",":","s",8,3),
        "JT_L2":("#8558A6","-.","^",7,2),"NC":("#8F682A","--","v",7,1)}


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def summary(values,scenes,seeds, *, allow_negative=False):
    if set(values)!={(seed,s) for seed in seeds for s in scenes}:
        raise ValueError("Incomplete or unexpected seed/scenario grid")
    data=np.array([[values[seed,s] for s in scenes] for seed in seeds],dtype=float)
    if not np.isfinite(data).all() or (not allow_negative and (data<0).any()):
        raise ValueError("Invalid delivered rate")
    rng=np.random.default_rng(811)
    sel_seed=rng.integers(len(seeds),size=(10000,len(seeds),1))
    sel_scene=rng.integers(len(scenes),size=(10000,1,len(scenes)))
    lo,hi=np.percentile(data[sel_seed,sel_scene].mean(axis=(1,2)),[2.5,97.5])
    return dict(mean_mbps=float(data.mean()),lower_mbps=lo,upper_mbps=hi,replicates=len(seeds),scenes=len(scenes))


def speed_points():
    confirmation=BASE/"confirmation-92f8eaafc694"
    raw=read_csv(confirmation/"diagnostics/scenarios.csv")
    grids={}
    def add(x,policy,seed,scene,rate):
        cells=grids.setdefault((x,policy),{})
        if (seed,scene) in cells:
            raise ValueError("Duplicate record")
        cells[seed,scene]=float(rate)
    for r in raw:
        if r["is_heuristic"]=="False":
            if int(r["decision_steps"])!=200 or int(r["num_agents"])!=30:
                raise ValueError("Wrong learned evaluation horizon or user count")
            add(int(float(r["speed"])),r["paper_actor"],int(r["training_seed"]),int(r["scenario_seed"]),r["sum_rate_mbps"])
    for r in read_csv(OUT/"speed-fixed-scenes.csv"):
        if int(r["steps"])!=200 or float(r["seconds"])!=100:
            raise ValueError("Wrong fixed-policy horizon")
        add(int(r["speed"]),r["policy"],0,int(r["scenario"]),r["rate_mbps"])
    points=[]
    for speed in (0,5,15,30):
        for p in LABELS:
            seeds=(101,211,307,419,523) if p in ("original","transformer","track_mlp") else (0,)
            points.append(dict(x=speed,policy=p,**summary(grids[speed,p],range(103000,103020),seeds)))
    published=json.loads((confirmation/"transformer_minus_original.json").read_text())
    for name,k in (("transformer","treatment_mbps"),("original","reference_mbps")):
        np.testing.assert_allclose([r["mean_mbps"] for r in points if r["policy"]==name],published[k],rtol=0,atol=1e-7)
    return points


def ap_points(all_seeds=False):
    names={"transformer":"transformer","matched_mlp":"track_mlp","paper_mappo":"original",
           "fixed_CB_L5":"CB_L5","fixed_JT_L2":"JT_L2","fixed_NC":"NC"}
    reg=json.loads((OUT/"ap-registration.json").read_text(encoding="utf-8-sig"))
    rows=read_csv(OUT/"ap-scenes.csv")
    if not reg["completed"] or len(rows)!=240:
        raise ValueError("Incomplete AP sweep")
    if all_seeds:
        added=read_csv(OUT/"ap-additional-seeds.csv")
        if len(added)!=480:
            raise ValueError("Incomplete additional trained-policy sweep")
        rows.extend(added)
    digests={}
    grids={}
    for r in rows:
        ap,sid,seed=int(r["aps"]),int(r["scene"]),int(r["training_seed"])
        if (float(r["speed_mps"]),int(r["num_ues"]),int(r["antennas_per_ap"]),float(r["bandwidth_mhz"]),
            int(r["horizon"]),float(r["objective_seconds"]))!=(15,30,4,20,200,100):
            raise ValueError("Inconsistent AP sweep protocol")
        policy=names[r["policy"]]
        cells=grids.setdefault((ap,policy),{})
        if (seed,sid) in cells or r["digest"]!=digests.setdefault((ap,sid),r["digest"]):
            raise ValueError("Duplicate or unpaired trajectory")
        cells[seed,sid]=float(r["jt_dedup_mbps"])
    points = [dict(x=ap,policy=p,**summary(grids[ap,p],range(90500,90508),
                (101,211,307,419,523) if all_seeds and p in ("original","track_mlp","transformer") else (101,)))
            for ap in (10,20,30,40,50) for p in LABELS]
    if all_seeds:
        comparisons=[]
        for ap in (10,20,30,40,50):
            treatment=grids[ap,"transformer"]
            for reference in ("track_mlp","original","CB_L5","JT_L2","NC"):
                learned=reference in ("track_mlp","original")
                baseline=grids[ap,reference]
                gains={(seed,scene):rate-baseline[seed if learned else 101,scene]
                       for (seed,scene),rate in treatment.items()}
                comparisons.append(dict(aps=ap,treatment="transformer",reference=reference,
                    **summary(gains,range(90500,90508),(101,211,307,419,523),allow_negative=True)))
        with (OUT/"ap-paired-gains.csv").open("w",newline="",encoding="utf8") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)
    return points


def render(points,stem,xlabel,subtitle,*,out=OUT):
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"pdf.fonttype":42})
    fig,ax=plt.subplots(figsize=(8.15,5.05))
    fig.subplots_adjust(left=.12,right=.96,bottom=.16,top=.75)
    fig.text(.12,.945,"100 秒平均系统交付速率",fontsize=17,weight="bold",color="#253344")
    fig.text(.12,.887,subtitle,fontsize=10,color="#526578")
    xs=sorted({r["x"] for r in points})
    for name,label in LABELS.items():
        rows=sorted((r for r in points if r["policy"]==name),key=lambda r:r["x"])
        if not rows:
            continue
        color,style,marker,size,z=STYLES[name]
        ax.plot([r["x"] for r in rows],[r["mean_mbps"] for r in rows],color=color,ls=style,marker=marker,
                ms=size,mfc="none",mew=1.55,lw=1.9,label=label,zorder=z)
    ax.set_xticks(xs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("系统 Sum Rate（Mbps）")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(axis="y",color="#DCE2E7",lw=.8)
    for edge in ("top","right"):
        ax.spines[edge].set_visible(False)
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),ncol=3,fontsize=9,columnspacing=2.3,
              handlelength=2.8,frameon=False,borderaxespad=0)
    for ext in ("png","pdf"):
        fig.savefig(out/f"{stem}.{ext}",dpi=190,bbox_inches="tight",pad_inches=.17)
    plt.close(fig)
    with (out/f"{stem}-points.csv").open("w",newline="",encoding="utf8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("axis",choices=("speed","aps","aps-five-seeds"))
    args=parser.parse_args()
    if args.axis=="speed":
        render(speed_points(),"sum-rate-vs-speed","用户速度（m/s）",
               "30 AP · 30 UE · 各速度单独训练 · 5 个训练种子 × 20 个测试场景")
    elif args.axis=="aps":
        render(ap_points(),"sum-rate-vs-aps","AP 数量",
               "30 UE · 15 m/s · 冻结 30 AP 训练权重 · 1 个训练种子 × 8 个开发场景")
    else:
        render(ap_points(True),"sum-rate-vs-aps-five-seeds","AP 数量",
               "30 UE · 15 m/s · 冻结 30 AP 训练权重 · 5 个训练种子 × 8 个开发场景")
