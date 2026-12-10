"""Paired same-speed rate differences on jointly feasible 100-second trajectories."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts.nc_switch_same_speed import CASES, SEEDS, SPEEDS, OUT
from scripts.report_nc_switch_dev import bootstrap


def main():
    with (OUT/'scenarios.csv').open() as f:
        bank = {(int(r['speed']), int(r['scene']), r['method']): r for r in csv.DictReader(f)}
    rng = np.random.default_rng(529071)
    draws = (rng.integers(len(SEEDS), size=(20000, len(SEEDS))),
             rng.integers(len(CASES), size=(20000, len(CASES))))

    def values(v, family, field):
        names = [f'{family}_s{s}' if family in ('track_mlp', 'transformer') else family for s in SEEDS]
        return np.array([[float(bank[v, sid, name][field]) for sid in CASES] for name in names])

    with (OUT/'common_feasible.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['speed', 'left', 'right', 'common_seed_scene_pairs', 'distinct_scenes',
                         'delta_mbps', 'paired_lo', 'paired_hi', 'usable_resamples'])
        for v in SPEEDS:
            left = 'transformer'
            for right in ('track_mlp', 'NC', 'CB_L5', 'strong1_CB_L2', 'strong3_CB_L2'):
                common = (values(v, left, 'full') * values(v, right, 'full')).astype(bool)
                diff = values(v, left, 'sum_mbps') - values(v, right, 'sum_mbps')
                writer.writerow([v, left, right, common.sum(), common.any(axis=0).sum(),
                                 *bootstrap(diff, common, draws)])


if __name__ == '__main__':
    main()
