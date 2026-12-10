"""Matched development study of displacement supervision for the same four-frame actors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import manifest, write, read
from run_paper_mobile import run_cell, COMMON


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("smoke", "dev"))
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    smoke = args.stage == "smoke"
    steps = 4 if smoke else 9600
    seeds = [137] if smoke else [137, 251]
    speeds = [30] if smoke else [0, 30, 5, 15]
    out = ROOT / "analysis_outputs/paper_mobile" / ("motion_forecast_" + args.stage)
    settings = dict(device="cpu", paper_radio_device="numpy", paper_share_actor=1, gamma=0,
                    reward_mode="team_rate", paper_motion_aux=.2, obs_frames=4)
    register = dict(sources=manifest(),settings=COMMON | settings,seeds=seeds,speeds=speeds,
                    actors=["track_mlp","transformer"],steps=steps,checkpoint="last full update",
                    scenarios=[90450] if smoke else list(range(90500,90508)))
    lock = out / "registration.json"
    if lock.exists() and read(lock) != register:
        raise ValueError("Existing development registration differs")
    write(lock,register)
    tasks = [(v,s,a) for s in seeds for v in speeds for a in register["actors"]]
    def run(task):
        v,s,a=task
        run_cell(out, args.stage, v, a, s, steps, settings)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run,tasks))
    if manifest() != register["sources"]:
        raise RuntimeError("Registered sources changed")


if __name__ == "__main__":
    main()
