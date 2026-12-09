"""Compare fixed 9,600 and 19,200-step checkpoints using matched scenarios and seeds."""
import argparse
import json
from pathlib import Path

import numpy as np


def measurements(panel, speed, actor):
    values = {}
    for path in sorted((panel / f'v{speed}').glob(f'{actor}_s*/evaluation.json')):
        record = json.loads(path.read_text())
        for row in record['scenarios']:
            key = (row['training_seed'], row['scenario_seed'])
            values[key] = (row['sum_rate_mbps'], row['initial_state_digest'])
    return values


def compare(early, late):
    reports = []
    for speed in (0, 5, 15, 30):
        for actor in ('original', 'mobility'):
            a, b = (measurements(p, speed, actor) for p in (early, late))
            if len(a) != 16 or a.keys() != b.keys() or any(a[k][1] != b[k][1] for k in a):
                raise ValueError('Expected two paired training seeds and eight paired scenes per policy')
            seeds, scenes = (sorted({k[i] for k in a}) for i in (0, 1))
            diff = np.array([[b[s, e][0]-a[s, e][0] for e in scenes] for s in seeds])
            rng = np.random.default_rng(811)
            tr = rng.integers(2, size=(5000, 2, 1))
            sc = rng.integers(8, size=(5000, 1, 8))
            ci = np.percentile(diff[tr, sc].mean(axis=(1, 2)), (2.5, 97.5))
            reports.append(dict(speed=speed, actor=actor, mean_change_mbps=float(diff.mean()),
                            paired_ci95_mbps=ci.tolist(), per_seed_change=diff.mean(axis=1).tolist()))
    print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('early', type=Path)
    parser.add_argument('late', type=Path)
    args = parser.parse_args()
    compare(args.early, args.late)
