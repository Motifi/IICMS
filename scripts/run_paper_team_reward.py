"""Matched MAPPO development ablation using delivered team throughput as the reward."""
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
    parser.add_argument("--steps", type=int, choices=(9600, 19200), default=9600)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    seeds = (137, 251)
    hashes = manifest()
    hashes["scripts/run_paper_team_reward.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    revision = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]
    out = OUT / f"team_dev_{args.steps}_{revision}"
    execution = dict(paper_share_actor=1, reward_mode="team_rate", device="cpu", paper_radio_device="numpy")
    write(out / "registration.json", dict(sources=hashes, settings=COMMON | execution,
          steps=args.steps, training_seeds=seeds, evaluation_seeds=list(range(90500, 90508)),
          actors=["original", "transformer"], speeds=SPEEDS, checkpoint="last full update"))

    def train(key):
        speed, seed, actor = key
        return run_cell(out, "dev", speed, actor, seed, args.steps, execution)

    keys = [(v, s, a) for s in seeds for v in SPEEDS for a in ("original", "transformer")]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = dict(zip(keys, pool.map(train, keys), strict=True))
    for filename, digest in hashes.items():
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Source changed during development ablation: {filename}")
    pairs = {(v, s, "original" if a == "original" else "mobility"): result
             for (v, s, a), result in results.items()}
    summarize(out, pairs, seeds, "dev")
    write(out / "contrast.json", dict(reference="shared MLP", treatment="shared AP-track Transformer",
          reward="instantaneous delivered team Sum Rate in Mbps", steps=args.steps))


if __name__ == "__main__":
    main()
