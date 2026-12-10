"""Replay the frozen 15 m/s sequential policies on the existing AP-count development grid."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.confirm_sequential_decoder import LOCK, RUN, SEEDS, decoded_panel, protocol, read, torch
from scripts.collect_figure_ap_sweep import APS, OUT, SCENES, evaluate_group, write_json
from scripts.plot_figure_sweeps import LABELS, read_csv, render, summary

CACHE = RUN.parent / "sequential_ap_sweep"
DEST = LOCK.parent
ACTORS = ("original", "track_mlp", "transformer")
FIXED = {"fixed_NC": "NC", "fixed_CB_L5": "CB_L5", "fixed_JT_L2": "JT_L2"}


def fixed_rows():
    rows = []
    for row in read_csv(OUT / "ap-scenes.csv"):
        if row["policy"] in FIXED:
            assert (int(row["horizon"]), float(row["objective_seconds"]), float(row["speed_mps"])) == (200,100,15)
            rows.append(dict(aps=int(row["aps"]), policy=FIXED[row["policy"]], seed=0,
                             scene=int(row["scene"]), digest=row["digest"], mbps=float(row["jt_dedup_mbps"])))
    return rows


def evaluate(task):
    torch.set_num_threads(1)
    aps, actor, seed = task
    path = CACHE / f"v15_{actor}_s{seed}_ap{aps}.json"
    base = read(RUN / "base" / "v15" / f"{actor}_s{seed}" / "evaluation.json")
    config = base["config"]
    if (config["num_aps"],config["paper_actor"],config["seed"],config["num_env_steps"],
        config["experiment_name"]) != (30,actor,seed,9600,f"seq_confirm_107500_v15_{actor}_s{seed}"):
        raise ValueError("Unexpected trained model")
    targets = {r["scene"]: r["digest"] for r in fixed_rows() if r["aps"] == aps and r["policy"] == "NC"}
    if set(targets) != set(SCENES):
        raise ValueError("Incomplete development scene registration")
    if path.is_file():
        rows = read(path)
    else:
        if actor == "original":
            _,_,raw,status = evaluate_group(actor,"learned",Path(base["run_dir"]),None,aps,
                                             CACHE/"scratch"/f"s{seed}",seed)
            if raw is None:
                raise ValueError(status)
            scores = [(r["scene"],r["digest"],r["jt_dedup_mbps"]) for r in raw]
        else:
            scenes = [dict(scenario_seed=s, initial_state_digest=targets[s]) for s in SCENES]
            # decoded_panel rolls out the modified environment and checks each actual reset digest.
            replay = dict(config=config | {"num_aps":aps}, scenarios=scenes, run_dir=base["run_dir"],
                          horizon=200, objective_seconds=100, evaluation_phase="validation",
                          evaluation_seeds=list(SCENES), evaluation_protocol={
                              "phase":"validation","seeds":list(SCENES),"horizon":200,"num_aps":aps})
            raw = decoded_panel(replay)["scenarios"]
            scores = [(r["scenario_seed"],r["initial_state_digest"],r["sum_rate_mbps"]) for r in raw]
        rows = [dict(aps=aps,policy=actor,seed=seed,scene=s,digest=d,mbps=rate) for s,d,rate in scores]
    if (len(rows)!=len(SCENES) or {r["scene"]:r["digest"] for r in rows}!=targets
            or any((r["aps"],r["policy"],r["seed"])!=task for r in rows)):
        raise ValueError(f"Unpaired or invalid AP sweep at {task}")
    if not path.exists():
        write_json(path,rows)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=2)
    jobs=parser.parse_args().jobs
    if jobs < 1 or read(LOCK)!=protocol():
        raise ValueError("Expected positive job count and frozen decoder protocol")
    rows=fixed_rows()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for group in pool.map(evaluate,product(APS,ACTORS,SEEDS)):
            rows.extend(group)
    points=[]
    grids={}
    for ap,name in product(APS,LABELS):
        selected=[r for r in rows if (r["aps"],r["policy"])==(ap,name)]
        seeds=SEEDS if name in ACTORS else (0,)
        grid={(r["seed"],r["scene"]):r["mbps"] for r in selected}
        if len(grid)!=len(selected):
            raise ValueError("Duplicate AP trajectory")
        grids[ap,name]=grid
        points.append(dict(x=ap,policy=name,**summary(grid,SCENES,seeds)))
    comparisons=[]
    for ap in APS:
        for reference in ("track_mlp","original","CB_L5","JT_L2","NC"):
            control=grids[ap,reference]
            gains={(s,i):rate-control[s if reference in ACTORS else 0,i]
                   for (s,i),rate in grids[ap,"transformer"].items()}
            comparisons.append(dict(aps=ap,reference=reference,**summary(gains,SCENES,SEEDS,allow_negative=True)))
    with (DEST/"ap-sweep-paired-gains.csv").open("w",newline="",encoding="utf8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    with (DEST/"ap-sweep-scenes.csv").open("w",newline="",encoding="utf8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    render(points,"sum-rate-vs-aps","AP 数量",
           "顺序解码 · 15 m/s · 30 UE · 30 AP 训练 · 5 个训练种子 × 8 个开发场景",out=DEST)


if __name__=="__main__":
    main()
