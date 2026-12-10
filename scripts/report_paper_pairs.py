"""Audit scenario pairing and compare delivered rate across training-reward settings."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import read, write
from run_paper_mobile import SPEEDS


def panel(directory, actor):
    cells = {}
    for file in directory.glob(f"v*/{actor}_s*/evaluation.json"):
        e = read(file)
        cfg = e["config"]
        key = (cfg["ue_speed"], cfg["seed"])
        if key in cells or cfg["paper_actor"] != actor:
            raise ValueError(f"Ambiguous policy cell: {file}")
        cells[key] = e
    return cells


def compute(treatment, reference, *, training_cost=None):
    if training_cost is None:
        training_cost = lambda config: config["num_env_steps"]
    if not treatment or treatment.keys() != reference.keys():
        raise ValueError("Incomplete paired data")
    seeds = sorted({s for v,s in treatment})
    if treatment.keys() != {(v,s) for v in SPEEDS for s in seeds}:
        raise ValueError("All speeds must have the same training seeds")
    rows, data = [], []
    panel_seeds = None
    phase = None
    for v in SPEEDS:
        by_seed = []
        for s in seeds:
            ts,rs = treatment[v,s],reference[v,s]
            if panel_seeds is None:
                panel_seeds, phase = rs["evaluation_seeds"], rs["evaluation_phase"]
            configs = []
            values = []
            for e in (ts,rs):
                if (e["objective_seconds"] != 100 or e["horizon"] != 200
                        or e["evaluation_seeds"] != panel_seeds or e["evaluation_phase"] != phase
                        or [r["scenario_seed"] for r in e["scenarios"]] != panel_seeds):
                    raise ValueError("Phase, trajectory length or seed order differs")
                env = e["evaluation_protocol"]["environment_config"].copy()
                # Training reward is computed after the physical outcome of a decision.
                env.pop("reward_mode")
                configs.append(env)
                values.append([r["sum_rate_mbps"] for r in e["scenarios"]])
                np.testing.assert_allclose(np.mean(values[-1]),e["sum_rate_mbps"],rtol=1e-10)
            if configs[0] != configs[1] or training_cost(ts["config"]) != training_cost(rs["config"]):
                raise ValueError("Unequal physical protocol or training budget")
            for t,r in zip(ts["scenarios"],rs["scenarios"],strict=True):
                if t["initial_state_digest"] != r["initial_state_digest"]:
                    raise ValueError("Unequal initial radio, backhaul or mobility state")
                rows.append(dict(speed=v,train_seed=s,scenario=r["scenario_seed"],reference=r["sum_rate_mbps"],
                                 treatment=t["sum_rate_mbps"],gain=t["sum_rate_mbps"]-r["sum_rate_mbps"]))
            by_seed.append(values)
        data.append(by_seed)
    t,r = np.moveaxis(np.asarray(data),2,0)
    delta = t-r
    rng = np.random.default_rng(811)
    nt,ns = delta.shape[1:]
    it = rng.integers(nt,size=(10000,nt,1))
    isc = rng.integers(ns,size=(10000,1,ns))
    def draw(x):
        return x[:,it,isc].mean(axis=(2,3))
    def ci(x, tail=2.5):
        return np.percentile(x,[tail,100-tail],axis=-1).T.tolist()
    samples = draw(delta)
    gain = delta.mean(axis=(1,2))
    base = r.mean(axis=(1,2))
    x = np.asarray(SPEEDS)-np.mean(SPEEDS)
    slope = x/(x@x)
    return dict(speeds=SPEEDS,training_seeds=seeds,scenario_seeds=panel_seeds,phase=phase,
                reference_mbps=base.tolist(),treatment_mbps=t.mean(axis=(1,2)).tolist(),
                gain_mbps=gain.tolist(),gain_ci95=ci(samples),gain_percent=(100*gain/base).tolist(),
                gain_percent_ci95=ci(100*samples/draw(r)),slope=float(slope@gain),slope_ci95=ci(slope@samples),
                adjacent_mbps=np.diff(gain).tolist(),adjacent_ci95=ci(np.diff(samples,axis=0)),
                adjacent_familywise_ci95=ci(np.diff(samples,axis=0),2.5/3),
                mean_gain=float(gain.mean()),mean_gain_ci95=ci(samples.mean(0))),rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("treatment","reference"):
        parser.add_argument("--"+label,required=True,type=Path)
        parser.add_argument("--"+label+"-actor",required=True)
    parser.add_argument("--out",required=True,type=Path)
    a=parser.parse_args()
    result, rows=compute(panel(a.treatment,a.treatment_actor),panel(a.reference,a.reference_actor))
    result.update(treatment=str(a.treatment.resolve()),reference=str(a.reference.resolve()),
                  treatment_actor=a.treatment_actor,reference_actor=a.reference_actor)
    write(a.out/"summary.json",result)
    with (a.out/"paired.csv").open("w",newline="",encoding="utf8") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(result["gain_mbps"],result["slope"],result["slope_ci95"])


if __name__ == "__main__":
    main()
