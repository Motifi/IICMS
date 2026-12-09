"""Compare fixed 9,600 and 19,200-step checkpoints using matched scenarios and seeds."""
import argparse
import json
from pathlib import Path

import numpy as np


def measurements(panel, speed, actor, budget):
    values = {}
    for path in sorted((panel / f'v{speed}').glob(f'{actor}_s*/evaluation.json')):
        record = json.loads(path.read_text())
        config = record['config']
        if (config['num_env_steps'] != budget or config['ue_speed'] != speed
                or config['paper_actor'] != actor or record['objective_seconds'] != 100
                or record['evaluation_phase'] != 'validation' or record['horizon'] != 200):
            raise ValueError(f'Incompatible development evaluation: {path}')
        for row in record['scenarios']:
            key = (row['training_seed'], row['scenario_seed'])
            if key in values or key[0] != config['seed']:
                raise ValueError(f'Duplicate or mismatched training seed in {path}')
            values[key] = (row['sum_rate_mbps'], row['initial_state_digest'])
    return values


def compare(early, late, actors=('original', 'mobility')):
    reports = []
    for speed in (0, 5, 15, 30):
        for actor in actors:
            a = measurements(early, speed, actor, 9600)
            b = measurements(late, speed, actor, 19200)
            if len(a) != 16 or a.keys() != b.keys() or any(a[k][1] != b[k][1] for k in a):
                raise ValueError('Expected two paired training seeds and eight paired scenes per policy')
            seeds, scenes = (sorted({k[i] for k in a}) for i in (0, 1))
            if len(seeds) != 2 or scenes != list(range(90500,90508)):
                raise ValueError('Unexpected training seed count or scenario panel')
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
    parser.add_argument('--actors', nargs='+', default=('original','mobility'))
    args = parser.parse_args()
    compare(args.early, args.late, args.actors)
