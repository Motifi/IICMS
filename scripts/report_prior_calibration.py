"""Recheck the frozen radio-prior combination on the earlier calibration panel."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import read, write
from scripts.report_paper_pairs import compute, panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("combined", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with (args.combined / "scenes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    scores = {(int(r["speed"]), int(r["train_seed"]), r["actor"], int(r["scenario"])): r for r in rows}
    if len(scores) != 128 or len(rows) != 128:
        raise ValueError("Expected sixteen policies on eight scenes")
    ordinary, combined = {}, {}
    for actor in ("original", "track_mlp", "transformer"):
        directory, = args.calibration.glob(f"mc_*_{actor}_0")
        ordinary[actor] = panel(directory, actor)
        combined[actor] = {}
        if actor == "original":
            continue
        for (v, seed), evaluation in ordinary[actor].items():
            scenarios = []
            for scene in evaluation["scenarios"]:
                row = scores.pop((v, seed, actor, scene["scenario_seed"]))
                if float(row["actor_mbps"]) != scene["sum_rate_mbps"]:
                    raise ValueError("Original checkpoint rate differs")
                scenarios.append(scene | {"sum_rate_mbps": float(row["combined_mbps"])})
            combined[actor][v, seed] = evaluation | {
                "scenarios": scenarios, "sum_rate_mbps": sum(s["sum_rate_mbps"] for s in scenarios)/len(scenarios)}
    if scores:
        raise ValueError("Extra combined policy scores")
    results = {}
    for label, reference in (("matched_mlp", combined["track_mlp"]), ("ordinary_transformer", ordinary["transformer"]),
                             ("paper_mappo", ordinary["original"])):
        results[label], _ = compute(combined["transformer"], reference)
    write(args.out/"contrasts.json", results)
    (args.out/"scenes.csv").write_bytes((args.combined/"scenes.csv").read_bytes())


if __name__ == "__main__":
    main()
