"""Audit matching deterministic speed panels and merge their measured quantities."""
import argparse
import csv
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.motion_eval import HISTORICAL, check, cf, CONF, digest, write, CONTROLS
import numpy as np


def trajectory(root, method, seed, speed, layout, steps):
    name = method if seed == 0 else f'{method}-{seed}'
    folder = root / f'v{speed}' / f'{name}-10' / str(layout)
    with patch.dict(CONF['common'], ue_speed=float(speed)):
        row = cf.validate_row(folder, dict(steps=steps, panel='main', period=10), name, layout)
    path = folder / 'trace.npz'
    with np.load(path) as data:
        a = data['actions']
        switch = (a[1:] != a[:-1]).mean()
    m = row['mode_share']
    return dict(method=method, seed=seed, layout=layout, speed=speed, mbps=row['sum_rate_mbps'],
                jt=m['JT'], cb=m['CB'], nc=m['NC'], switch=switch, discard=row['loads_mbps']['discard'],
                data=row['loads_mbps']['dl_data'], control=row['loads_mbps']['dl_control'],
                execution='deterministic', scenario=row['scenario'], sha256=digest(path), **row['peaks'])


def read_results(root, methods):
    cfg = cf.read(root/'config.json')
    steps = cfg['steps']
    check(cfg['panel'] == 'main' and cfg['period'] == 10 and cfg['execution'] == 'deterministic',
          'Unexpected protocol')
    if root.resolve() == HISTORICAL.resolve():
        check(cfg['protocol']=='peer-speed-development-v1' and steps==500 and
              cfg['revision'].startswith('e41175b'), 'Expected e41175b speed development')
        for spec in cfg['models']:
            check(digest(Path(spec['path']))==spec['sha256'], 'Historical model changed')
        check(digest(Path(cfg['model']))==cfg['model_sha256'], 'Historical credit changed')
        layouts, seeds = cfg['seeds'], cfg['training']
        archive = None
    else:
        check(cfg['protocol']=='peer-motion-eval-v1', 'Unexpected speed evaluation')
        complete = cf.read(root/'completed.json')
        check(digest(root/'results.csv')==complete['sha256'] and
              digest(root/'frozen.json')==complete['frozen'], 'Summary changed')
        for k, v in cf.read(root/'frozen.json').items():
            check(digest(root/k)==v, 'Frozen inputs changed')
        with (root/'results.csv').open(encoding='utf8') as f:
            archive = {(r['method'],int(r['seed']),int(r['speed']),int(r['layout'])): r
                       for r in csv.DictReader(f)}
        check(len(archive)==complete['count'], 'Duplicate or missing results')
        layouts, seeds = cfg['layouts'], cfg['seeds']
    for method in methods:
        for s in ([0] if method in CONTROLS else seeds):
            for v in cfg['speeds']:
                for l in layouts:
                    row = trajectory(root, method, s, v, l, steps)
                    if archive is not None:
                        original = archive[method,s,v,l]
                        check(all(str(row[k])==original[k] for k in row), 'Measured row differs')
                    yield row, steps


def combine(arms, target):
    rows, paths, protocol = [], {}, {}
    horizon = None
    for folder, methods in arms:
        protocol[str(folder)] = dict(methods=methods, config=digest(folder/'config.json'),
                                      sources=digest(folder/'source_sha256.json'))
        coverage = set()
        for row, steps in read_results(folder, methods):
            key = row['speed'], row['layout']
            coverage.add(key)
            check(paths.setdefault(key, row['scenario']) == row['scenario'], 'Mismatched paths')
            if horizon is None:
                horizon = steps
            check(horizon == steps, 'Different simulation durations')
            rows.append(row)
        check(set(paths)==coverage, 'Different speed or layout coverage')
    keys = {(r['method'],r['seed'],r['speed'],r['layout']) for r in rows}
    check(len(keys)==len(rows)==len({key[:2] for key in keys})*len(paths), 'Incomplete pairing')
    target.mkdir(parents=True, exist_ok=False)
    path = target/'results.csv'
    with path.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(target/'config.json', dict(protocol='motion-join-v1', sources=protocol, steps=horizon,
                                    count=len(rows), sha256=digest(path)))
    write(target/'source_sha256.json', {'scripts/motion_join.py':digest(Path(__file__)),
          'scripts/motion_eval.py':digest(ROOT/'scripts/motion_eval.py'), **cf.sources()})
    print(len(rows), 'trajectories verified in', len(paths), 'paired speed-layout cells')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--arm', action='append', nargs='+', required=True, metavar='DIR_OR_METHOD')
    a = p.parse_args()
    combine([(Path(x[0]), x[1:]) for x in a.arm], a.root)
