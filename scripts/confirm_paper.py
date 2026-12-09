"""Calibrate two policies on disjoint seeds, lock choices, and evaluate one new blind panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import manifest, read, write
from run_paper_mobile import COMMON, OUT, SPEEDS, run_cell, summarize

MODELS = {"reference": ("original", 0), "shared_transformer": ("transformer", 1)}
LR_GRID = (0.0001, 0.0003)
CAL_SEEDS = (353, 467)
FINAL_SEEDS = (101, 211, 307, 419, 523)
CAL_PANEL = (90600, 8, "validation")
FINAL_PANEL = (103000, 20, "test")

def sources():
    data = manifest()
    data["scripts/confirm_paper.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return data

def lock_write(path, data):
    if path.exists() and read(path) != data:
        raise ValueError(f"Refuse to replace an existing study lock: {path}")
    write(path, data)

def confirmatory_intervals(pairs):
    # Resample the two independent axes, preserving pairs at each speed and across speeds.
    raw = []
    for speed in SPEEDS:
        by_seed = []
        for seed in FINAL_SEEDS:
            a,b = (pairs[speed,seed,k] for k in ("original","mobility"))
            assert a["evaluation_phase"] == b["evaluation_phase"] == "test"
            assert a["evaluation_seeds"] == b["evaluation_seeds"] == list(range(103000,103020))
            assert a["evaluation_protocol"]["test_protocol_id"] == b["evaluation_protocol"]["test_protocol_id"]
            by_seed.append([y["sum_rate_mbps"]-x["sum_rate_mbps"]
                            for x,y in zip(a["scenarios"],b["scenarios"],strict=True)])
        raw.append(by_seed)
    diff = np.asarray(raw)
    nt, ns = diff.shape[1:]
    rng = np.random.default_rng(811)
    t = rng.integers(nt,size=(5000,nt,1))
    s = rng.integers(ns,size=(5000,1,ns))
    draws = diff[:,t,s].mean(axis=(2,3))
    adjacent = np.diff(draws,axis=0)
    tail = 100*.05/(2*adjacent.shape[0])
    return {"equal_speed_mean_gain_mbps": float(diff.mean()),
            "equal_speed_mean_gain_ci95": np.percentile(draws.mean(0),[2.5,97.5]).tolist(),
            "adjacent_bonferroni_ci95_family": np.percentile(adjacent,[tail,100-tail],axis=1).T.tolist(),
            "per_seed_gain_by_speed_mbps": diff.mean(axis=2).T.tolist()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "lock", "final"))
    parser.add_argument("--steps", type=int, choices=(9600,19200), required=True)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    hashes = sources()
    revision = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]
    study = OUT / f"confirm_{revision}_{args.steps}"
    reg = dict(steps=args.steps, sources=hashes, methods=MODELS, lrs=LR_GRID,
               train_calibration=CAL_SEEDS, train_final=FINAL_SEEDS,
               calibration=CAL_PANEL, final=FINAL_PANEL, speeds=SPEEDS,
               simulation=COMMON, backend=["cpu","numpy"], checkpoint="last full update",
               selection="mean delivered Mbps averaged equally over all four speeds, seeds and scenes; ties choose lower learning rate")
    reg = json.loads(json.dumps(reg))
    lock_write(study/"registration.json",reg)
    def cell_folder(stage, label, lr):
        return study / stage / f"{revision}_{args.steps}_{stage}_{label}_{lr:g}"
    def lock():
        choices, scores = {}, {}
        for label in MODELS:
            actor, _ = MODELS[label]
            scores[label] = {}
            for lr in LR_GRID:
                rates = []
                for v in SPEEDS:
                    for seed in CAL_SEEDS:
                        e = read(cell_folder("calibrate",label,lr)/f"v{v}/{actor}_s{seed}/evaluation.json")
                        assert e["evaluation_seeds"] == list(range(90600,90608))
                        assert e["evaluation_phase"] == "validation"
                        rates.append(e["sum_rate_mbps"])
                scores[label][str(lr)] = float(np.mean(rates))
            choices[label] = max(LR_GRID,key=lambda lr:(scores[label][str(lr)],-lr))
        return dict(registration=reg, choices=choices, calibration_mean_mbps=scores)
    if args.phase == "lock":
        lock_write(study/"freeze.json",lock())
        return
    final = args.phase=="final"
    if final:
        frozen = read(study/"freeze.json")
        if frozen != lock():
            raise ValueError("Frozen inputs or calibration records changed")
        # A second frozen model must not reuse this held-out scenario range.
        claim = OUT/"confirmatory-103000-103019.json"
        identity = dict(study=study.name, lock_sha256=hashlib.sha256((study/"freeze.json").read_bytes()).hexdigest())
        try:
            with claim.open("x", encoding="utf8") as stream:
                json.dump(identity, stream)
        except FileExistsError:
            if read(claim) != identity:
                raise ValueError("These blind seeds already belong to another frozen study")
    seeds, panel = (FINAL_SEEDS, FINAL_PANEL) if final else (CAL_SEEDS, CAL_PANEL)
    keys = [(label,lr,v,s) for s in seeds for v in SPEEDS for label in MODELS
            for lr in ((frozen["choices"][label],) if final else LR_GRID)]
    def run(key):
        label, lr, speed, seed = key
        if hashes!=sources():
            raise RuntimeError("Source changed during the study")
        actor, sharing = MODELS[label]
        return run_cell(cell_folder(args.phase,label,lr),"dev",speed,actor,seed,args.steps,
                        dict(paper_share_actor=sharing,device="cpu",paper_radio_device="numpy",lr=lr),
                        panel=panel)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results=dict(zip(keys,pool.map(run,keys)))
    if hashes!=sources():
        raise RuntimeError("Source changed during evaluation")
    if final:
        pairs = {(v,s,"original" if label=="reference" else "mobility"):e for (label,lr,v,s),e in results.items()}
        summarize(study/"blind",pairs,seeds,"dev")
        summary=read(study/"blind/summary.json")
        summary.update(stage="blind",phase="test",scenario_seeds=list(range(103000,103020)),
                       freeze_sha256=hashlib.sha256((study/"freeze.json").read_bytes()).hexdigest())
        summary.update(confirmatory_intervals(pairs))
        write(study/"blind/summary.json",summary)

if __name__=="__main__":
    main()
