"""Summarize paired focal-action tests, resampling whole training trajectories."""
import csv
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1]/"reports/paper-mobile/development"


def main():
    out=BASE/"prefix-channel-sampling"
    with (out/"slots.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (BASE/"prefix-credit-diagnostic/slots.csv").open() as f:
        original=list(csv.DictReader(f))
    if len(rows)!=640 or len(rows)!=len(original):
        raise ValueError("Expected 640 paired focal users")
    for a,b in zip(rows,original,strict=True):
        if any(a[k]!=b[k] for k in ("speed","scene","step","ue","factual_mbps")):
            raise ValueError("The Monte Carlo generator changed the factual trajectory")
        np.testing.assert_allclose(float(a["oracle_gain"]),float(b["greedy_oracle_gain"]),atol=1e-7)
    picks=np.random.default_rng(811).integers(8,size=(10000,8))
    stats=[]
    for speed in (0,5,15,30):
        groups=[[r for r in rows if int(r["scene"])==sid and int(r["speed"])==speed] for sid in range(450008,450016)]
        if any(len(g)!=20 for g in groups):
            raise ValueError("Unexpected per-trajectory count")
        metrics={k:np.array([np.mean([float(r[k]) for r in g]) for g in groups])
                 for k in ("realized_gain_8","realized_gain_32","validation_gain_8","validation_gain_32","oracle_gain")}
        metrics["paired_32_minus_8"]=metrics["realized_gain_32"]-metrics["realized_gain_8"]
        for name,x in metrics.items():
            low,high=np.percentile(x[picks].mean(1),[2.5,97.5])
            stats.append(dict(speed=speed,metric=name,mean_mbps=x.mean(),ci_low=low,ci_high=high))
    with (out/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    for r in stats:
        if r["metric"] in ("realized_gain_32","paired_32_minus_8"):
            print(r)


if __name__=="__main__":
    main()
