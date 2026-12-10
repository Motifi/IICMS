"""Summarize history interventions, training convergence and resource measurements."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    out=p.parse_args().out
    curves=read_csv(out/"training-curves.csv")
    replays=read_csv(out/"history-replay.csv")
    stats=[]
    measurements=[]
    fig,axes=plt.subplots(2,2,figsize=(9.4,6),sharex=True,layout="constrained")
    speeds=(0,5,15,30)
    rng=np.random.default_rng(811)
    seeds=rng.integers(2,size=(10000,2,1))
    scenes=rng.integers(8,size=(10000,1,8))
    for v,ax in zip(speeds,axes.flat):
        for flag in (0,1):
            for actor in ("track_mlp","transformer"):
                def selected(rows):
                    return [r for r in rows if int(r["difference"])==flag and r["actor"]==actor and float(r["speed"])==v]
                group=sorted(selected(replays),key=lambda r:(int(r["seed"]),int(r["scene"])))
                if [(int(r["seed"]),int(r["scene"])) for r in group]!=[(s,t) for s in (137,251) for t in range(90500,90508)]:
                    raise ValueError("Incomplete history ablation")
                delta=np.array([float(r["full_mbps"])-float(r["repeated_mbps"]) for r in group]).reshape(2,8)
                low,high=np.percentile(delta[seeds,scenes].mean((1,2)),[2.5,97.5])
                def mean(k):
                    return np.mean([float(r[k]) for r in group])
                stats.append(dict(speed=v,actor=actor,difference=flag,full_minus_repeated=delta.mean(),
                                  lower=low,upper=high,changed_decisions=sum(int(r["changed_on_nominal_states"]) for r in group),
                                  decisions=96000,mean_tv=mean("mean_probability_distance"),
                                  mean_entropy=mean("mean_entropy_nats"),mean_win_probability=mean("mean_win_probability")))
                updates=sorted(selected(curves),key=lambda r:(int(r["seed"]),int(r["environment_steps"])))
                steps=np.arange(400,9601,400)
                if [int(r["environment_steps"]) for r in updates]!=steps.tolist()*2:
                    raise ValueError("Incomplete training history")
                rates=np.array([float(r["sum_rate_mbps"]) for r in updates]).reshape(2,24)
                color="tab:blue" if actor=="transformer" else "tab:orange"
                ax.plot(steps,rates.mean(0),color=color,ls="-" if flag else "--",
                        label=f"{'TF' if actor=='transformer' else 'MLP'}, {'difference' if flag else 'ordinary'}")
                measurements.append(dict(speed=v,actor=actor,difference=flag,
                    mean_rollout_seconds=np.mean([float(r["rollout_seconds"]) for r in updates]),
                    mean_update_seconds=np.mean([float(r["update_seconds"]) for r in updates])))
        ax.set_title(f"{v} m/s")
        ax.set_ylabel("Rollout sum rate (Mbps)")
        ax.grid(axis="y",alpha=.2)
    axes[0,0].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Environment steps")
    fig.savefig(out/"training-curves.pdf")
    plt.close(fig)
    for name,data in (("history-summary.csv",stats),("timing.csv",measurements)):
        with (out/name).open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
    summary=json.loads((out/"paired.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.5),layout="constrained")
    for k,label in (("ordinary_gap","Ordinary"),("difference_gap","History difference")):
        r=summary[k]
        line,=axes[0].plot(speeds,r["treatment_mbps"],"o-",label=label+" TF")
        axes[0].plot(speeds,r["reference_mbps"],"x--",color=line.get_color(),label=label+" MLP")
        axes[1].plot(speeds,r["gain_mbps"],"o-",label=label)
        ci=np.array(r["gain_ci95"])
        axes[1].fill_between(speeds,ci[:,0],ci[:,1],alpha=.14)
    axes[0].set_ylabel("Delivered sum rate (Mbps)")
    axes[1].set_ylabel("TF minus matched MLP (Mbps)")
    axes[1].axhline(0,ls="--",lw=.8,color=".4")
    for ax in axes:
        ax.set_xlabel("UE speed (m/s)")
        ax.set_xticks(speeds)
        ax.legend(fontsize=8)
        ax.grid(axis="y",alpha=.2)
    fig.savefig(out/"rate-and-gain.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
