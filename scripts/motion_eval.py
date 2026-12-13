"""Paired deterministic peer-speed rollouts. Freeze before running or resuming."""
import argparse
import csv
import tempfile
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import peer_confirm as cf
from scripts.peer_control import CONF, DEV, Window, digest, write
import numpy as np
import torch

HISTORICAL = ROOT / 'analysis_outputs/peer-speed-development-v1'
CHECKS = cf.DEFAULT_LIGHT / 'confirm'
OLD = ('attention', 'dense', 'paper_gain')
CONTROLS = (*cf.FIXED, cf.DIRECT)
TRAIN = (827, 137, 431)


def check(value, reason):
    if not value:
        raise ValueError(reason)


def sources(new):
    paths = [Path(__file__)]
    if new:
        paths.extend(ROOT / 'scripts' / ('motion_' + s + '.py') for s in ('model', 'train', 'data', 'credit'))
    return cf.sources() | {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def plan(a):
    for p, h in cf.read(CHECKS / 'frozen.json').items():
        check(digest(CHECKS / p) == h, 'Historical freeze changed')
    original = cf.read(CHECKS / 'config.json')
    check(digest(Path(original['model'])) == original['model_sha256'], 'Credit drift')
    cfg = {k: original[k] for k in ['model', 'model_sha256', 'candidates', 'panel', 'period',
                                    'rssi', 'execution', 'margin']}
    check(cfg['period'] == 10 and cfg['execution'] == 'deterministic', 'Protocol drift')
    cfg.update(protocol='peer-motion-eval-v1', steps=a.steps, speeds=a.speeds,
               layouts=a.layouts, seeds=a.seeds, methods=a.methods, compare_old=a.compare_old,
               actors={}, common=dict(CONF['common'], ue_speed='per trajectory'))
    for key in ['layouts', 'speeds', 'seeds', 'methods']:
        check(len(cfg[key]) == len(set(cfg[key])), 'Duplicate ' + key)
    check(a.steps >= 20 and a.steps % 10 == 0 and min(a.speeds) >= 0, 'Invalid horizon/speed')
    check(set(a.layouts) <= set(DEV).union(range(27620000,27621000), range(27630000,27630020)),
          'Use registered development or confirmation layouts')
    if a.compare_old:
        check(set(a.layouts) <= set(DEV) and set(a.speeds) <= {0,3,10,15,20,30} and a.steps <= 500,
              'Historical comparisons require compatible development prefixes')
    contracts = {}
    for method in a.methods:
        if method in CONTROLS:
            continue
        stage = 'init' if method.endswith('_init') else 'final'
        kind = method.removesuffix('_init')
        for s in a.seeds:
            name = f'{method}-{s}'
            if kind in OLD:
                spec = next(x for x in original['models'] if x['policy'] == f'{kind}-{s}')
                folder = Path(spec['path']).parent
                check(digest(folder / 'final.pt') == spec['sha256'] and
                      digest(folder.parent / 'config.json') == spec['training_config'] and
                      digest(folder.parent / 'source_sha256.json') == spec['training_sources'],
                      'Historical model drift')
            else:
                check(a.models is not None, 'Specify --models directory')
                folder = a.models.resolve() / str(s) / kind
                info = cf.read(folder.parent / 'config.json')
                args = info['args']
                check(info['protocol'] == 'motion-mappo-v1' and info['seed'] == s and
                      info['selection'] == 'fixed final' and info['period'] == 10 and
                      kind in args['kinds'] and args['reward'] == 'team' and
                      all(27610000 <= l < 27620000 for group in info['scene'] for l, _ in group),
                      'Unexpected training panel or objective')
                contract = (info['data'], {k:v for k,v in args.items() if k not in ('seeds','kinds','root')})
                check(contracts.setdefault('train', contract) == contract, 'Training budgets differ')
                ck = torch.load(folder / (stage + '.pt'), map_location='cpu', weights_only=True)
                check((ck['kind'],ck['seed'],ck['stage'],ck['update'],ck['period'],ck['panel'],ck['reward']) ==
                      (kind,s,stage,0 if stage == 'init' else args['updates'],10,'main','team'),
                      'Wrong checkpoint')
            path = folder / (stage + '.pt')
            h = digest(path)
            check(h == cf.read(folder / 'completed.json')['hashes'][stage], 'Checkpoint drift')
            cfg['actors'][name] = dict(kind=kind, seed=s, panel='main', policy=name, period=10,
                path=str(path), sha256=h, stage=stage, config=digest(folder.parent / 'config.json'),
                sources=digest(folder.parent / 'source_sha256.json'))
    if any(l >= 27630000 for l in a.layouts):
        check(a.layouts == list(range(27630000,27630020)) and a.steps == 10000 and
              a.seeds == list(TRAIN) and a.speeds == [3,10,15,20,30] and
              a.methods == ['st','mlp',*OLD,*CONTROLS], 'Invalid blind protocol')
        cfg['statistics'] = dict(repetitions=50000, seed=261214, primary='st', endpoints=[3,30],
                                 source=digest(ROOT/'scripts/motion_stats.py'))
    return cfg


def trajectory(root, cfg, v, layout, name):
    CONF['common']['ue_speed'] = float(v)
    dest = root / f'v{v}'
    folder = cf.folder_for(dest, cfg, name, layout)
    spec = cfg['actors'].get(name)
    if not folder.exists():
        with tempfile.TemporaryDirectory(dir=root) as work:
            tmp = Path(work)
            if spec is not None and spec['kind'] not in OLD:
                from scripts.motion_model import policy
                cf.control.evaluate(tmp, 'main', layout, name, 10, cfg['steps'], policy(spec))
            else:
                cf.evaluate(tmp, dict(cfg, models=list(cfg['actors'].values())), name, layout)
            staged = cf.folder_for(tmp, cfg, name, layout)
            cf.validate_row(staged, cfg, name, layout)
            write(staged / 'verified.json', dict(trace=digest(staged/'trace.npz'),
                  run=digest(staged/'run.json'), lock=digest(root/'frozen.json')))
            folder.parent.mkdir(exist_ok=True, parents=True)
            staged.rename(folder)
    check(cf.read(folder / 'verified.json') == dict(trace=digest(folder/'trace.npz'),
          run=digest(folder/'run.json'), lock=digest(root/'frozen.json')), 'Row changed after completion')
    row = cf.validate_row(folder, cfg, name, layout)
    path = folder / 'trace.npz'
    with np.load(path) as data:
        act = data['actions']
        switch = float((act[1:] != act[:-1]).mean())
        if cfg['compare_old'] and (not spec or (spec['kind'] in OLD and spec['stage'] == 'final')):
            with np.load(HISTORICAL / path.relative_to(root)) as old:
                for k in data.files:
                    check(np.array_equal(data[k], old[k][:len(act)]), f'Historical mismatch: {path} {k}')
    return dict(method=name if not spec else name.rsplit('-', 1)[0], seed=spec['seed'] if spec else 0,
                layout=layout, speed=v, mbps=row['sum_rate_mbps'], jt=row['mode_share']['JT'],
                cb=row['mode_share']['CB'], nc=row['mode_share']['NC'], switch=switch,
                discard=row['loads_mbps']['discard'], data=row['loads_mbps']['dl_data'],
                control=row['loads_mbps']['dl_control'], execution='deterministic',
                scenario=row['scenario'], sha256=digest(path), **row['peaks'])


def initial(v, layout, steps):
    CONF['common']['ue_speed'] = float(v)
    sim = Window('main', layout, steps)
    try:
        c = sim.c
        check(np.allclose(c._radio.fading.doppler, v*1.9e9/299792458) and
              np.all(c._speed == v), 'Wrong Doppler')
        h = sim.geo.copy()
        for arr in (c.users_xy, c.mu, c._waypoints, c._rate_req_mbps):
            h.update(arr.tobytes())
        return h.hexdigest()
    finally:
        sim.close()


def run(a):
    started = time.perf_counter()
    cfg = plan(a)
    new = any(m['kind'] not in OLD for m in cfg['actors'].values())
    before = sources(new)
    root = a.root
    if not root.exists():
        check(a.freeze_only or max(a.layouts) < 27630000, 'Freeze before opening the blind panel')
        root.mkdir(parents=True)
        write(root / 'config.json', cfg)
        write(root / 'source_sha256.json', before)
        write(root / 'frozen.json', {k:digest(root / k) for k in ['config.json','source_sha256.json']})
    lock = cf.read(root / 'frozen.json')
    check(cfg == cf.read(root / 'config.json') and before == cf.read(root / 'source_sha256.json')
          and all(digest(root / k) == lock[k] for k in ['config.json','source_sha256.json']),
          'Refusing incompatible resume')
    print('Freeze', digest(root / 'frozen.json'), flush=True)
    if a.freeze_only:
        return
    for layout in a.layouts:
        check(len({initial(v, layout, a.steps) for v in a.speeds}) == 1, 'Different deployments')
    names = [m for m in a.methods if m in CONTROLS] + list(cfg['actors'])
    tasks = [(v, l, n) for l in a.layouts for v in a.speeds for n in names]
    rows, scenarios = [], {}
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        pending = [pool.submit(trajectory, root, cfg, *job) for job in tasks]
        for i, f in enumerate(as_completed(pending), 1):
            r = f.result()
            key = r['speed'], r['layout']
            check(scenarios.setdefault(key, r['scenario']) == r['scenario'], 'Unpaired paths')
            rows.append(r)
            if i % len(names) == 0:
                print(i, '/', len(tasks), round(time.perf_counter() - started, 1), 's', flush=True)
    check(sources(new) == before and cfg == plan(a), 'Inputs changed during run')
    with (root / 'results.csv').open('w', newline='', encoding='utf8') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda x:(x['speed'], x['layout'], x['method'], x['seed'])))
    print(a.speeds)
    for method in a.methods:
        print(method, [round(np.mean([x['mbps'] for x in rows if x['speed']==v
                                     and x['method']==method]).item(), 3) for v in a.speeds])
    write(root / 'completed.json', dict(count=len(rows), sha256=digest(root / 'results.csv'),
          frozen=digest(root / 'frozen.json'), seconds=time.perf_counter()-started))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--models', type=Path)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--methods', nargs='+', required=True)
    p.add_argument('--layouts', nargs='+', type=int, default=list(DEV))
    p.add_argument('--speeds', nargs='+', type=int, default=[3, 15, 30])
    p.add_argument('--seeds', nargs='+', type=int, default=list(TRAIN))
    p.add_argument('--compare-old', action='store_true')
    p.add_argument('--freeze-only', action='store_true')
    p.add_argument('--jobs', type=int, default=12)
    torch.set_num_threads(1)
    run(p.parse_args())
