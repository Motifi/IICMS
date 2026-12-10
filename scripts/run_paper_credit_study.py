"""Factorial AP-track backbone and peer-action credit study on development scenes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import manifest, write
from run_paper_mobile import COMMON, OUT, SPEEDS, run_cell, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--frames", type=int, choices=(1, 4), default=4)
    args = parser.parse_args()
    hashes = manifest()
    hashes[Path(__file__).relative_to(ROOT).as_posix()] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:10]
    out = OUT / f"credit_{fingerprint}_f{args.frames}"
    seeds = (137, 251)
    steps = 9600
    actors = ("track_mlp", "transformer")
    settings = dict(paper_share_actor=1, reward_mode="team_rate", gamma=0.0,
                    obs_frames=args.frames, device="cpu", paper_radio_device="numpy")
    write(out/"registration.json", dict(settings=COMMON | settings, sources=hashes, training_seeds=seeds,
          speeds=SPEEDS, steps=steps, eval_seeds=list(range(90500,90508)),
          actors=actors, peer_credit=[0,1], checkpoint="last full update"))
    tasks = [(v,s,credit,a) for s in seeds for v in SPEEDS for credit in (0,1) for a in actors]

    def run(task):
        speed, seed, credit, actor = task
        folder = out / f"{out.name}_p{credit}"
        return run_cell(folder, "dev", speed, actor, seed, steps,
                        settings | {"paper_peer_baseline": credit})

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = dict(zip(tasks,pool.map(run,tasks),strict=True))
    if any(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in hashes.items()):
        raise RuntimeError("Source changed during credit study")
    for credit in (0,1):
        paired = {(v,s,tag):results[v,s,credit,a] for v in SPEEDS for s in seeds
                  for tag,a in zip(("original","mobility"),actors,strict=True)}
        summarize(out/f"transformer_minus_track_mlp_p{credit}",paired,seeds,"dev")
    for a in actors:
        paired = {(v,s,tag):results[v,s,c,a] for v in SPEEDS for s in seeds
                  for tag,c in (("original",0),("mobility",1))}
        summarize(out/f"credit_effect_{a}",paired,seeds,"dev")


if __name__ == "__main__":
    main()
