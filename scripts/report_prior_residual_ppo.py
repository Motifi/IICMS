"""Pair the residual fine-tuning experiment with the matched actor and the frozen prior policy."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import read, write
from scripts.report_paper_pairs import panel, compute


def index(path, actor_key):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    scores = {(r[actor_key], int(r["speed"]), int(r["train_seed"]), int(r["scenario"])): r for r in rows}
    if len(rows) != 128 or len(scores) != len(rows):
        raise ValueError("Expected two actors and 64 distinct rows per actor")
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("prior_csv", type=Path)
    p.add_argument("paper_panel", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    metadata = read(a.run/"metadata.json")
    residual = index(a.run/"scenes.csv", "backbone")
    prior = index(a.prior_csv, "actor")
    methods = {}
    for actor in metadata["backbones"]:
        template = panel(ROOT/metadata["development_panel"], actor)
        for method, source, column in (("residual", residual, "residual_mbps"), ("prior", prior, "combined_mbps")):
            cells = {}
            for (v, seed), e in template.items():
                scenes = []
                for scene in e["scenarios"]:
                    row = source[actor, v, seed, scene["scenario_seed"]]
                    if method == "residual" and scene["initial_state_digest"] != row["baseline_digest"]:
                        raise ValueError("Mismatched scene")
                    base = float(row["baseline_mbps" if method == "residual" else "actor_mbps"])
                    if abs(base - scene["sum_rate_mbps"]) > 1e-6:
                        raise ValueError("Mismatched starting checkpoint")
                    scenes.append(scene | {"sum_rate_mbps": float(row[column])})
                cells[v,seed] = e | {"scenarios": scenes, "sum_rate_mbps": sum(s["sum_rate_mbps"] for s in scenes)/len(scenes)}
            methods[method,actor] = cells
    results = {}
    for key, ref in (("residual_mlp", methods["residual","track_mlp"]), ("inference_prior", methods["prior","transformer"]),
                     ("paper_mappo", panel(a.paper_panel,"original"))):
        results[key], _ = compute(methods["residual","transformer"], ref)
    write(a.out/"contrasts.json", {"additional_budget": metadata["extra_steps"], "contrasts": results})
    for name in ("scenes.csv", "curves.csv"):
        (a.out/name).write_bytes((a.run/name).read_bytes())


if __name__ == "__main__":
    main()
