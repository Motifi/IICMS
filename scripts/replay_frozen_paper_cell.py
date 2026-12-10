"""Reproduce one previously published blind cell using its frozen source and settings."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

REPORTS = Path(__file__).resolve().parents[1] / "reports/paper-mobile"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", required=True, choices=("original", "track_mlp", "transformer"))
    p.add_argument("--speed", required=True, type=int, choices=(0, 5, 15, 30))
    p.add_argument("--seed", required=True, type=int, choices=(101, 211, 307, 419, 523))
    p.add_argument("--output", required=True, type=Path, help="New directory for an independent replay")
    args = p.parse_args()
    panel = REPORTS / "confirmation-92f8eaafc694"
    lock = json.loads((panel/"freeze.json").read_text(encoding="utf8"))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(REPORTS/"confirmation-source.zip") as archive:
        if set(archive.namelist()) != set(lock["sources"]):
            raise ValueError("Source archive has different members from the freeze")
        for name, digest in lock["sources"].items():
            target = (out/name).resolve()
            if not target.is_relative_to(out):
                raise ValueError("Source path escapes the replay directory")
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Frozen source mismatch: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    sys.path.insert(0,str(out))
    from run_paper_mobile import run_cell
    result = run_cell(out/"replica","dev",args.speed,args.actor,args.seed,lock["steps"],
                      lock["common"] | lock["settings"][args.actor],
                      panel=(lock["scenarios"][0],len(lock["scenarios"]),"test"))
    contrast = json.loads((panel/f"{args.actor}_minus_heuristic.json").read_text(encoding="utf8"))
    expected = {r["scenario"]:r["treatment"] for r in contrast["paired_scenes"]
                if r["speed"] == args.speed and r["train_seed"] == args.seed}
    deltas = {s["scenario_seed"]:s["sum_rate_mbps"]-expected[s["scenario_seed"]]
              for s in result["scenarios"]}
    assert sorted(deltas) == lock["scenarios"]
    summary = dict(actor=args.actor,speed=args.speed,training_seed=args.seed,mean_mbps=result["sum_rate_mbps"],
                   maximum_absolute_deviation_mbps=max(map(abs,deltas.values())),per_scenario_deviation_mbps=deltas)
    (out/"replay.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
