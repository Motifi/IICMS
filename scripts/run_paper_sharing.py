"""Train and compare parameter sharing and AP-track attention at a fixed environment-step budget."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import manifest, read, write
from run_paper_mobile import OUT, SPEEDS, run_cell, summarize

MODELS = {"reference": ("original", 0), "shared_mlp": ("original", 1),
          "shared_attention": ("mobility", 1), "shared_transformer": ("transformer", 1)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, choices=(9600,19200), default=9600)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    stamps = manifest()
    stamps["scripts/run_paper_sharing.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    revision = hashlib.sha256(json.dumps(stamps,sort_keys=True).encode()).hexdigest()[:12]
    out = OUT/f"sharing_dev_{args.steps}_{revision}_cpu_numpy"
    write(out/"sources.json",stamps)
    seeds = (137,251)
    keys = [(speed,seed,label) for seed in seeds for speed in SPEEDS for label in MODELS]
    def run(key):
        speed,seed,label = key
        actor,sharing = MODELS[label]
        # run_cell builds experiment_name from folder.name, unique across variants and budgets.
        variant = out / f"{out.name}_{label}"
        execution = dict(device="cpu",paper_radio_device="numpy",paper_share_actor=sharing)
        return run_cell(variant,"dev",speed,actor,seed,args.steps,execution)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = dict(zip(keys,pool.map(run,keys)))
    if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest for name,digest in stamps.items()):
        raise RuntimeError("Source changed during candidate panel")
    contrasts = [(label, "reference") for label in MODELS if label != "reference"]
    contrasts += [("shared_transformer", "shared_mlp"), ("shared_transformer", "shared_attention")]
    for treatment, reference in contrasts:
        name = f"{treatment}_minus_{reference}"
        pairs = {(v, s, a): results[v, s, reference if a == "original" else treatment]
                 for v in SPEEDS for s in seeds for a in ("original", "mobility")}
        summarize(out / name, pairs, seeds, "dev")
        write(out / name / "contrast.json", {"treatment": treatment, "reference": reference,
                                             "units": "delivered Mbps", "steps": args.steps})

if __name__ == "__main__":
    main()
