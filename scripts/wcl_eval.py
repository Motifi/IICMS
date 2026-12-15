"""Paired deterministic mobility trials. The CLI cannot open a confirmation set."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.peer_control import CONF, PEAKS, digest, sources, write
from scripts.wcl_data import PLAN, RADIO_FILES
from scripts.wcl_policy import expand, radio, read
from scripts.wcl_inertia import controller, validate
from scripts.wcl_window import StudyWindow, affinity
from scripts.wcl_heterogeneous import configure
from scripts.wcl_sensitivity import request
import numpy as np


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def code(extra=()):
    names = ['wcl_data','wcl_value','wcl_policy','wcl_student','wcl_heterogeneous','motion_model','motion_data',
             'peer_features','peer_interventions','wcl_calibration','wcl_sensitivity','wcl_inertia']
    return sources(PLAN, *RADIO_FILES, Path(__file__), *(ROOT/f'scripts/{n}.py' for n in names), *extra)


def build(stage, recipes, layouts, speeds, seeds, steps, panel='main',profile='base'):
    plan = read(PLAN)
    if stage == 'development':
        if (steps not in plan['screening']['horizons_steps'] or
                any(i not in plan['data']['development'] and not 31510000 <= i < 31511000 for i in layouts)
                or not all(0 <= i <= 40 for i in speeds) or not set(seeds) <= set(plan['training_seeds'])):
            raise ValueError('Outside development allocation')
    elif stage == 'validation':
        val = plan['validation']
        if (profile!='base' or (layouts, speeds, seeds, steps, panel) !=
                (val['layouts'], val['speeds_mps'], plan['training_seeds'], val['steps'], plan['panel'])):
            raise ValueError('Must use the full registered validation set')
    else:
        raise ValueError('This entry point only handles development and validation')
    return configuration(stage, recipes, layouts, speeds, seeds, steps, panel,profile)


def expand_trials(recipes,seeds,profile):
    if profile not in ('base','mixed96','dense96','offset-plus','offset-minus','offset-grid'):
        raise ValueError('Unknown propagation profile')
    for recipe in recipes:
        validate(recipe)
        options = recipe.copy()
        inertia = options.pop('inertia',0.)
        predictor = options.pop('predictor','common')
        suppress = options.pop('suppress_cb',False)
        if (type(suppress) is not bool or
                (suppress and options.get('precoder',{}).get('spatial') not in ('full','local'))):
            raise ValueError('CB suppression requires an all-user leakage rule')
        if (predictor not in ('common','group','individual','individual-exact','adaptive','calibrated',
                              'upper','no-peer-variance')
                or (predictor in ('calibrated','no-peer-variance') and options.get('taps',64)<40)
                or (predictor!='common' and not options.get('taps',64))):
            raise ValueError('Inconsistent predictor configuration')
        for arm in expand(options,seeds):
            yield dict(arm,predictor=predictor,profile=profile,suppress_cb=suppress,inertia=inertia)


def configuration(stage, recipes, layouts, speeds, seeds, steps, panel,profile='base'):
    for ids in ([x['name'] for x in recipes], layouts, speeds, seeds):
        if not ids or len(ids) != len(set(ids)):
            raise ValueError('Duplicate or empty axis')
    arms = list(expand_trials(recipes,seeds,profile))
    return dict(protocol='wcl-trials-v2', stage=stage, execution='deterministic', period=10,
                layouts=layouts, speeds=speeds, train_seeds=seeds, steps=steps, panel=panel,profile=profile,
                common=CONF['common'] | dict(ue_speed='per job', objective_horizon=steps),
                capacity_mbps=CONF['panels'][panel], arms=arms, recipes=recipes,
                python=sys.version, numpy=np.__version__)


def metrics(actions, rates, loads, latency):
    windows = len(actions)
    if (actions.shape != (windows,30) or rates.shape != actions.shape or loads.shape != (windows,4)
            or latency.shape != (windows,) or actions.dtype.kind not in 'iu' or actions.min() < 0
            or actions.max() > 8 or any(not np.isfinite(a).all() or a.min() < 0 for a in (rates,loads,latency))):
        raise ValueError('Invalid time series')
    changed = actions[1:] != actions[:-1]
    return dict(mbps=float(rates.sum(1).mean()), p05=float(np.percentile(rates.mean(0),5)),
                jt=float((actions < 4).mean()), cb=float(((actions >= 4) & (actions < 8)).mean()),
                nc=float((actions == 8).mean()), change=float(changed.mean()) if changed.size else 0.,
                decision_ms=float(latency.mean()), decision_p95_ms=float(np.percentile(latency,95)),
                **dict(zip(('data','dl_ctl','ul_ctl','drop'), loads.mean(0).tolist())))


def trace_path(root, arm, layout, speed):
    return root/'traces'/arm['name']/str(arm['seed'])/f'{layout}-{speed}.npz'


def summary(fields, steps):
    if (len(fields['actions'])*10 != steps or len(fields['rate_requirement']) != 30
            or not np.isfinite(fields['rate_requirement']).all()
            or not (np.asarray(fields['peaks']) <= [.200001,4,1.000001,1.000001,.001]).all()):
        raise ValueError('Invalid duration, peak or traffic requirements')
    row = metrics(fields['actions'], fields['window_ue_mbps'], fields['loads_mbps'], fields['decision_ms'])
    unit = 1e6 * steps * .01
    row.update(qos=float(fields['satisfied'])/(steps*30), copies=float(fields['copies'])/unit,
               air=float(fields['air'])/unit, extra_dl=float(fields['side_bits'])/unit,
               **dict(zip(('tx0','tx1','tx2'), (fields['transmitting'] / (steps*30)).tolist())),
               **dict(zip(PEAKS,fields['peaks'].tolist())))
    if not (row['mbps'] <= min(row['copies'],row['air'])+1e-6 and 0 <= row['qos'] <= 1 and
            row['extra_dl'] <= row['dl_ctl']+1e-7 and row['copies'] <= row['data']+1e-6):
        raise ValueError('Aggregate bit counts are inconsistent')
    return row


def rollout(task):
    root, arm, layout, speed, steps, panel, key, mask = task
    work = time.perf_counter()
    observed = affinity()
    if mask is not None and observed != mask:
        raise RuntimeError('Unexpected worker affinity')
    policy = controller(arm)
    simulation = StudyWindow(panel,layout,steps,speed,radio(arm['radio']))
    rates, actions, loads, latency = [], [], [], []
    try:
        configure(simulation,layout,speed,arm['profile'],arm['predictor'])
        for _ in range(steps//10):
            started = time.perf_counter_ns()
            action = request(policy,simulation.c,arm)
            latency.append((time.perf_counter_ns()-started)*1e-6)
            rate, load = simulation.step(action)
            actions.append(action.copy())
            rates.append(rate)
            loads.append(load)
        fields = dict(actions=np.asarray(actions, dtype=np.int8), window_ue_mbps=np.asarray(rates),
                      loads_mbps=np.asarray(loads), decision_ms=np.asarray(latency), satisfied=simulation.qos,
                      copies=simulation.copies, air=simulation.air, side_bits=simulation.side_bits,
                      peaks=simulation.peaks, transmitting=simulation.transmitted,
                      rate_requirement=simulation.c._rate_req_mbps.copy())
        row = dict(name=arm['name'], seed=arm['seed'], layout=layout, speed=speed, steps=steps,
                   first=simulation.first.hexdigest(), scenario=simulation.scenario(), affinity=observed,
                   **summary(fields,steps))
        path = trace_path(root,arm,layout,speed)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix('.part.npz')
        np.savez_compressed(tmp, **fields)
        tmp.replace(path)
        row.update(sha256=digest(path), trial=key, seconds=time.perf_counter()-work)
        write(path.with_suffix('.json'),row)
        return row
    finally:
        simulation.close()


def verify(task, details):
    root, arm, layout, speed, steps, panel, key, mask = task
    path = trace_path(root,arm,layout,speed)
    row = read(path.with_suffix('.json'))
    if (row['name'] != arm['name'] or row['seed'] != arm['seed'] or row['layout'] != layout
            or row['speed'] != speed or row['steps'] != steps or row['trial'] != key
            or (mask is not None and row['affinity'] != mask) or digest(path) != row['sha256']):
        raise ValueError(f'Inconsistent completed trial {path}')
    if details:
        with np.load(path,allow_pickle=False) as f:
            expected = summary(dict(f),steps)
        if expected.items() - row.items():
            raise ValueError(f'Trace mismatch at {path}')
    return row


def check_pairing(rows):
    first, scenarios = {}, {}
    for row in rows:
        i, v = row['layout'], row['speed']
        if (first.setdefault(i,row['first']) != row['first'] or
                scenarios.setdefault((i,v),row['scenario']) != row['scenario']):
            raise ValueError('Unpaired physical realization')


def tasks(root, cfg, key, mask):
    return [(root,arm,layout,v,cfg['steps'],cfg['panel'],key,mask)
            for layout in cfg['layouts'] for v in cfg['speeds'] for arm in cfg['arms']]


def execute(root, cfg, jobs, mask=None, extra=()):
    """Only resume matching, hash-verified trials. Never replace a completed run."""
    src = code(extra)
    key = fingerprint([src,cfg])
    if root.exists():
        if (read(root/'config.json') != cfg or read(root/'source_sha256.json') != src
                or (root/'completed.json').exists()):
            raise ValueError('Incompatible or completed experiment')
    else:
        root.mkdir(parents=True)
        write(root/'config.json',cfg)
        write(root/'source_sha256.json',src)
    begin = time.perf_counter()
    todo = tasks(root,cfg,key,mask)
    remaining = []
    for task in todo:
        if trace_path(*task[:4]).with_suffix('.json').is_file():
            verify(task,True)
        else:
            remaining.append(task)
    def progress(n):
        write(root/'progress.json', dict(done=len(todo)-len(remaining)+n, total=len(todo),
              seconds=time.perf_counter()-begin, this_invocation=n, jobs=jobs))
    progress(0)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for n,future in enumerate(as_completed([pool.submit(rollout,task) for task in remaining]),1):
            future.result()
            if n % min(jobs,5) == 0 or n == len(remaining):
                progress(n)
    if (src != code(extra) or read(root/'config.json') != cfg or read(root/'source_sha256.json') != src
            or list(expand_trials(cfg['recipes'],cfg['train_seeds'],cfg['profile'])) != cfg['arms']):
        raise ValueError('Inputs changed during experiment')
    rows = [verify(t,True) for t in todo]
    check_pairing(rows)
    with (root/'results.csv').open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(root/'completed.json', dict(trial=key,traces=len(rows),paired=True,verified=True,
          hashes={k:digest(root/k) for k in ('config.json','source_sha256.json','results.csv')}))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--recipes',type=Path,required=True)
    p.add_argument('--stage',choices=['development','validation'],default='development')
    p.add_argument('--layouts',type=int,nargs='+',default=[87501,87509,87519,87520])
    p.add_argument('--speeds',type=int,nargs='+',default=[3,15,30])
    p.add_argument('--seeds',type=int,nargs='+',default=[827])
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--panel',choices=list(CONF['panels']),default='main')
    p.add_argument('--profile',choices=['base','dense96','mixed96','offset-plus','offset-minus','offset-grid'],
                   default='base')
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--affinity',type=int)
    a = p.parse_args()
    if a.stage == 'validation':
        protocol = read(PLAN)
        val = protocol['validation']
        a.layouts,a.speeds,a.seeds,a.steps = val['layouts'],val['speeds_mps'],protocol['training_seeds'],val['steps']
    cfg = build(a.stage,read(a.recipes),a.layouts,a.speeds,a.seeds,a.steps,a.panel,a.profile)
    rows = execute(a.root,cfg,a.jobs,a.affinity)
    for recipe in cfg['recipes']:
        print(recipe['name'], [round(np.mean([r['mbps'] for r in rows
              if r['name']==recipe['name'] and r['speed']==v]),3) for v in cfg['speeds']])
