"""Freeze a paired comparison before opening the independent mobile panel."""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import peer_assess as assess
from scripts import peer_control as control
from scripts import peer_teacher_eval as teacher
from scripts.peer_light import LIGHT
from scripts.peer_paired import paired_statistics
import numpy as np
import torch


SPEC = ROOT / 'configs/peer_confirm.json'
FIXED = ('greedy', 'rssi-dc')
DIRECT = 'corrected-greedy'
DEFAULT_LIGHT = ROOT / 'analysis_outputs/peer-light-v1'
read = assess.read


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sources():
    extra = [Path(__file__), SPEC, *(ROOT/f'scripts/peer_{name}.py' for name in
             ('teacher_eval', 'train', 'credit', 'paired', 'interventions', 'teach'))]
    return assess.source_hashes() | control.sources(*extra)


def check_protocol(cfg):
    require(cfg['protocol'] == 'peer-light-confirm-v2' and cfg['panel'] == 'main'
            and cfg['steps'] == 10000 and cfg['period'] == 10 and cfg['execution'] == 'deterministic'
            and cfg['training'] == [827, 137, 431] and cfg['checkpoint'] == 'final'
            and cfg['rssi'] == [1., 20.] and cfg['margin'] == 1.
            and cfg['seeds'] == list(range(26121301, 26121321)), 'Unregistered protocol')
    require(cfg['primary'] == [['attention', 'light'], ['light', 'greedy'],
            ['greedy', 'rssi-dc']], 'Invalid primary comparisons')


def check_training(folder, kind, seed, cfg, shared):
    """Cross-check the final weights, warm labels, training layouts and simulation sources."""
    meta = read(folder/'config.json')
    params = meta['args']
    epochs = cfg['light_epochs'] if kind == cfg['light'] else 16
    require(meta['protocol'] == 'peer-ctde-v1' and meta['selection'] == 'fixed final'
            and params['seed'] == seed and params['panel'] == cfg['panel'] and kind in params['kinds']
            and params['reward'] == 'team' and params['period'] == cfg['period']
            and params['epochs'] == epochs and params['updates'] == 12
            and params['margin'] == cfg['margin'], f'Training mismatch at {folder}')
    for key in ('teacher_sha256', 'credit_sha256'):
        require(meta[key] == shared[key], f'Different {key}')
    settings = {k:v for k,v in params.items()
                if k not in ('root','kinds','teacher','credit','seed','epochs')}
    require(shared.setdefault('settings',settings) == settings, 'Unmatched training parameters')
    layouts = np.random.default_rng(seed).choice(np.arange(76000,86000),
              size=(params['updates'],params['workers']),replace=False).tolist()
    require(layouts == meta['training_seeds'], 'Unexpected training layouts')
    hashes = read(folder/'source_sha256.json')
    require(all(hashes.get(k) == v for k,v in control.sources().items()), 'Different training simulator')
    path = folder/kind/'final.pt'
    completed = read(folder/kind/'completed.json')
    require(completed['updates'] == params['updates']
            and completed['windows'] == params['updates']*params['workers']*params['length']
            and completed['hashes']['final'] == control.digest(path), 'Incomplete training')
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    require(ckpt['update'] == params['updates'] and ckpt['reward'] == params['reward']
            and ckpt['kind'] == kind and ckpt['seed'] == seed, 'Wrong training checkpoint')
    spec, = assess.describe_models([path], None, cfg['steps'])
    require(spec['panel'] == cfg['panel'] and spec['period'] == cfg['period'], 'Checkpoint mismatch')
    spec.update(policy=f'{kind}-{seed}', epochs=epochs, training_config=control.digest(folder/'config.json'),
                training_sources=control.digest(folder/'source_sha256.json'))
    return spec


def plan(base, light_root, light, light_epochs=16):
    cfg = read(SPEC)
    check_protocol(cfg)
    require(light in LIGHT, 'Choose the adapted independent actor before confirmation')
    require(light_epochs in (16,48), 'Unexpected independent pretraining budget')
    base, light_root = base.resolve(), light_root.resolve()
    credit = base/'credit-v2'
    src = read(credit/'config.json')['source']
    demo = read(base/'teacher/config.json')
    require(src['seeds'] == list(range(86000,86096)) and demo['seeds'] == list(range(75000,75192))
            and src['panel'] == demo['panel'] == cfg['panel']
            and src['period'] == demo['period'] == cfg['period'], 'Mismatched demonstrations')
    shared = dict(teacher_sha256=control.digest(base/'teacher/teacher.npz'),
                  credit_sha256=control.digest(credit/'features.pt'))
    cfg.update(light=light, light_epochs=light_epochs, base=str(base), light_root=str(light_root), models=[],
               model=str(credit/'features.pt'), model_sha256=shared['credit_sha256'],
               candidates=src['candidates'], training_contract=shared)
    suffix = '' if light_epochs == 16 else f'-{light_epochs}'
    for s in cfg['training']:
        for kind in ('attention',light,'dense'):
            folder = light_root/f'{light}-{s}{suffix}' if kind == light else base/f'credit-{s}'
            cfg['models'].append(check_training(folder,kind,s,cfg,shared))
    return cfg


def freeze(root, cfg):
    root.mkdir(parents=True, exist_ok=False)
    control.write(root/'config.json',cfg)
    control.write(root/'source_sha256.json',sources())
    control.write(root/'frozen.json', {k:control.digest(root/k) for k in
                                      ('config.json','source_sha256.json')})


def reload_plan(root):
    for name in ('config.json','source_sha256.json'):
        require(control.digest(root/name) == read(root/'frozen.json')[name], 'Frozen plan changed')
    cfg = read(root/'config.json')
    require(sources() == read(root/'source_sha256.json'), 'Confirmation source changed')
    require(cfg == plan(Path(cfg['base']),Path(cfg['light_root']),cfg['light'],cfg['light_epochs']),
            'Confirmation inputs changed')
    return cfg


def policies(cfg):
    return [*FIXED, DIRECT, *(m['policy'] for m in cfg['models'])]


def evaluate(root, cfg, name, seed):
    args = (root,cfg['panel'],seed,name,cfg['period'],cfg['steps'],cfg['rssi'])
    if name in FIXED:
        control.reference_task(args)
    elif name == DIRECT:
        teacher.task((cfg,root,seed))
    else:
        model = next(m for m in cfg['models'] if m['policy'] == name)
        assess.run((root,model,seed,cfg['steps']))


def validate_row(folder, cfg, name, seed):
    """Recompute all reported metrics from the action, delivered-rate and load traces."""
    steps, period = cfg['steps'], cfg['period']
    expected = control.settings(cfg['panel'],seed,steps)
    require(read(folder/'config.json') == expected, f'Mismatched radio at {folder}')
    r = read(folder/'run.json')
    require((r['policy'],r['seed'],r['period'],r['steps'],r['seconds']) ==
            (name,seed,period,steps,steps*expected['slot_dt']), f'Wrong trajectory at {folder}')
    peaks = np.array([r['peaks'][k] for k in control.PEAKS])
    require(np.all((peaks >= 0) & (peaks <= [.200001,4.,1.000001,1.000001,.001])),
            f'Invalid peak at {folder}')
    with np.load(folder/'trace.npz') as data:
        a, x, loads = (data[k] for k in ('actions','window_ue_mbps','loads_mbps'))
        require(a.shape == x.shape == (steps//period,30) and a.dtype.kind in 'iu'
                and a.min() >= 0 and a.max() < 9 and np.isfinite(x).all() and x.min() >= 0
                and loads.shape == (steps//period,4) and np.isfinite(loads).all()
                and loads.min() >= -1e-8, f'Invalid traces at {folder}')
        reported = [r['sum_rate_mbps'],r['p05'],r['change_fraction'],
                    *(r['mode_share'][k] for k in ('NC','CB','JT')),
                    *(r['loads_mbps'][k] for k in ('dl_data','dl_control','ul_control','discard'))]
        measured = [x.sum(1).mean(),np.percentile(x.mean(0),5),
                    (a[1:] != a[:-1]).sum() / (30*max(steps-1,1)),
                    (a == 8).mean(),((a >= 4) & (a < 8)).mean(),(a < 4).mean(),*loads.mean(0)]
        require(np.allclose(reported,measured,atol=1e-9,rtol=0), f'Invalid metrics at {folder}')
    return r


def folder_for(root, cfg, name, seed):
    return root/f"{name}-{cfg['period']}"/str(seed)


def execute(root, cfg, jobs):
    """Only completed, checked rows are reused when resuming a frozen run."""
    tasks = []
    for seed in cfg['seeds']:
        for name in policies(cfg):
            folder = folder_for(root,cfg,name,seed)
            if folder.exists():
                validate_row(folder,cfg,name,seed)
            else:
                tasks.append((name,seed))
    print(f'{len(tasks)} trajectories pending', flush=True)
    if not tasks:
        return
    with ProcessPoolExecutor(max_workers=jobs, initializer=torch.set_num_threads,
                             initargs=(1,)) as pool:
        pending = [pool.submit(evaluate,root,cfg,name,seed) for name,seed in tasks]
        for i,future in enumerate(as_completed(pending),1):
            future.result()
            if i % len(policies(cfg)) == 0:
                print(f'{i}/{len(pending)} completed', flush=True)


def summarize(root, cfg, *, output=None):
    """Write a derived comparison separately when the original run is archived."""
    output = root if output is None else output
    rows = [validate_row(folder_for(root,cfg,n,s),cfg,n,s)
            for s in cfg['seeds'] for n in policies(cfg)]
    summary = control.summarize(rows,cfg['seeds'])
    def vector(name):
        values = summary[f"{name}-{cfg['period']}"]['by_seed']
        return [values[s] for s in cfg['seeds']]
    rates = {n:vector(n) for n in (*FIXED,DIRECT)}
    for k in ('attention',cfg['light'],'dense'):
        rates[k] = [vector(f'{k}-{s}') for s in cfg['training']]
    stats = paired_statistics(rates,cfg['light'],**cfg['bootstrap'])
    stats.update(layouts=cfg['seeds'],training=cfg['training'],protocol=cfg['protocol'])
    control.write(output/'summary.json',summary)
    control.write(output/'comparison.json',stats)
    with (output/'paired.csv').open('w',encoding='utf8',newline='') as f:
        out = csv.writer(f)
        out.writerow(['layout',*policies(cfg)])
        for i,s in enumerate(cfg['seeds']):
            out.writerow([s,*(vector(n)[i] for n in policies(cfg))])
    for name,metric in stats['methods'].items():
        print(name,round(metric['mean_mbps'],3))
    for k in stats['primary_pairs']:
        d = stats['comparisons'][k]
        print(k,round(d['mean_delta_mbps'],3),d['ci95_mbps'])
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['freeze','run','verify'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--light',choices=LIGHT)
    p.add_argument('--light-epochs',type=int,choices=(16,48))
    p.add_argument('--light-root',type=Path,default=DEFAULT_LIGHT)
    p.add_argument('--base',type=Path,default=control.OUT)
    p.add_argument('--jobs',type=int,default=12)
    args = p.parse_args()
    if args.jobs < 1 or (args.light is None) == (args.action == 'freeze') or (
            args.light_epochs is not None and args.action != 'freeze'):
        p.error('Specify --light only when freezing, and use at least one worker')
    if args.action == 'freeze':
        freeze(args.root,plan(args.base,args.light_root,args.light,args.light_epochs or 16))
        print('Frozen',control.digest(args.root/'frozen.json'))
        return
    cfg = reload_plan(args.root)
    if args.action == 'run':
        execute(args.root,cfg,args.jobs)
        reload_plan(args.root)
    summarize(args.root,cfg)


if __name__ == '__main__':
    main()
