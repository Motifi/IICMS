"""Matched team-reward experiment with immediate throughput as the PPO critic target."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import manifest, write
from run_paper_mobile import COMMON, OUT, SPEEDS, run_cell, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    seeds = (137, 251)
    steps = 9600
    hashes = manifest()
    name = Path(__file__).relative_to(ROOT).as_posix()
    hashes[name] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    revision = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]
    folder = OUT / f"one_step_dev_{steps}_{revision}"
    settings = dict(paper_share_actor=1, reward_mode="team_rate", gamma=0.0,
                    device="cpu", paper_radio_device="numpy")
    write(folder / "registration.json", dict(sources=hashes, settings=COMMON | settings,
          training_seeds=seeds, speeds=SPEEDS, eval_seeds=list(range(90500,90508)),
          steps=steps, estimand="100-second actual delivered team Sum Rate",
          checkpoint="last full update", comparison="shared Transformer minus shared MLP"))
    tasks = [(v, s, a) for s in seeds for v in SPEEDS for a in ("original","transformer")]

    def train(task):
        speed, seed, actor = task
        return run_cell(folder, "dev", speed, actor, seed, steps, settings)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pairs = {(v,s,"original" if a == "original" else "mobility"): e
                 for (v,s,a), e in zip(tasks, pool.map(train,tasks),strict=True)}
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):
        raise RuntimeError("Source changed during one-step experiment")
    summarize(folder, pairs, seeds, "dev")


if __name__ == "__main__":
    main()
