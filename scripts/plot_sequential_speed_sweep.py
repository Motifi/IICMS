"""Draw the independent speed sweep with the same six policies as the AP figure."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.confirm_sequential_baselines import fixed_trajectory, load_base
from scripts.confirm_sequential_decoder import LOCK, RUN, SEEDS, SCENES, SPEEDS, protocol, read
from scripts.export_sequential_confirmation import load_learned
from scripts.plot_figure_sweeps import LABELS, render, summary
from scripts.collect_figure_ap_sweep import write_json


def fixed_group(task):
    speed, policy = task
    base, _ = load_base(RUN, speed)
    path = RUN.parent / "sequential_speed_fixed" / f"v{speed}_{policy}.json"
    if path.exists():
        rows = read(path)
    else:
        rows = []
        for scene in base["scenarios"]:
            rate, _ = fixed_trajectory(base, scene, policy)
            rows.append(dict(speed=speed, policy=policy, scene=scene["scenario_seed"],
                             digest=scene["initial_state_digest"], mbps=rate))
        write_json(path, rows)
    if ([(r["speed"], r["policy"], r["scene"], r["digest"]) for r in rows] !=
            [(speed, policy, s["scenario_seed"], s["initial_state_digest"]) for s in base["scenarios"]]):
        raise ValueError("Unpaired fixed-policy trajectories")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs",type=int,default=2)
    jobs=p.parse_args().jobs
    if jobs<1 or protocol()!=read(LOCK):
        raise ValueError("Expected frozen evaluation protocol")
    learned=load_learned(RUN,"test")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows=[r for group in pool.map(fixed_group,product(SPEEDS,("CB_L5","JT_L2","NC"))) for r in group]
    points=[]
    for speed,policy in product(SPEEDS,LABELS):
        if (policy,speed,SEEDS[0]) in learned:
            seeds=SEEDS
            cells={(seed,s["scenario_seed"]):s["sum_rate_mbps"] for seed in seeds
                   for s in learned[policy,speed,seed]["scenarios"]}
        else:
            seeds=(0,)
            cells={(0,r["scene"]):r["mbps"] for r in rows if (r["speed"],r["policy"])==(speed,policy)}
        points.append(dict(x=speed,policy=policy,**summary(cells,SCENES,seeds)))
    dest=LOCK.parent
    with (dest/"speed-fixed-scenes.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    render(points,"sum-rate-vs-speed-six-policies","用户速度（m/s）",
           "顺序解码 · 30 AP · 30 UE · 各速度单独训练 · 5 个训练种子 × 20 个测试场景",out=dest)


if __name__=="__main__":
    main()
