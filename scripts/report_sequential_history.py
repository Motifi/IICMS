"""Pair full and current-frame PPO branches on the two sequential-decoder panels."""
import csv
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1] / "reports/paper-mobile/development"


def rows(directory):
    with (directory / "scenes.csv").open() as stream:
        result = {(int(r["speed"]), int(r["train_seed"]), int(r["scenario"]), r["actor"]): r
                  for r in csv.DictReader(stream) if r["sequential"] == "1"}
    if len(result) != 128:
        raise ValueError(f"Incomplete panel {directory}")
    return result


def main():
    out = BASE / "sequence-history"
    summary = []
    for suffix in ("", "-calibration"):
        full = rows(BASE / ("sequential-decoder" + suffix))
        for center in ("", "-centered"):
            repeated = rows(BASE / ("sequence-history" + center + suffix))
            if full.keys() != repeated.keys():
                raise ValueError("Unpaired inputs")
            for speed in (0, 5, 15, 30):
                keys = sorted(key for key in full if key[0] == speed and key[-1] == "transformer")
                seeds = sorted({key[1] for key in keys})
                scenes = sorted({key[2] for key in keys})
                if len(seeds) != 2 or len(scenes) != 8 or keys != [
                        (speed, seed, scene, "transformer") for seed in seeds for scene in scenes]:
                    raise ValueError("Expected a complete crossed seed and scene grid")
                changes = []
                for v, seed, scene, _ in keys:
                    pair = []
                    digests = set()
                    for actor in ("transformer", "track_mlp"):
                        key = v, seed, scene, actor
                        digests.update([full[key]["digest"], repeated[key]["digest"]])
                        pair.append(float(full[key]["rate_mbps"]) - float(repeated[key]["rate_mbps"]))
                    if len(digests) != 1:
                        raise ValueError("Initial scenario differs")
                    changes.append(pair)
                tf, mlp = np.moveaxis(np.asarray(changes).reshape(2, 8, 2), -1, 0)
                diff = tf - mlp
                rng = np.random.default_rng(811)
                sampled = diff[rng.integers(2, size=(10000, 2, 1)), rng.integers(8, size=(10000, 1, 8))]
                low, high = np.percentile(sampled.mean(axis=(1, 2)), [2.5, 97.5])
                summary.append(dict(panel=suffix.strip("-") or "development", center=center.strip("-") or "original",
                                    speed=speed, transformer=tf.mean(), matched_mlp=mlp.mean(),
                                    interaction=diff.mean(), lower=low, upper=high))
    with (out / "interaction.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print((out / "interaction.csv").read_text())


if __name__ == "__main__":
    main()
