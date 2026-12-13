"""Offline training pairs under a causal background. No simulated branches in deployed actors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy, copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.peer_control import Window, baseline, original_obs, write, sources, OUT, digest
from scripts.peer_features import tokens
import numpy as np


def alternative(sim, action, period):
    twin = copy(sim)
    twin.geo = sim.geo.copy()
    twin.env = deepcopy(sim.env)
    twin.c = twin.env.env
    twin.peaks = sim.peaks.copy()
    try:
        rate, reward, _ = twin.advance(action, period)
        return rate, reward, twin.scenario()
    finally:
        twin.close()


def generate(task):
    panel, seed, period, windows, candidates = task
    sim = Window(panel, seed, windows*period)
    focal = np.random.default_rng([seed,281]).permutation(30)[:windows]
    rows = []
    try:
        for u in focal:
            a = baseline(sim.c,'greedy')
            x, p = tokens(sim.c)[u], original_obs(sim.c)[u]
            estimates = {}
            for action in candidates:
                if a[u]!=action:
                    b = a.copy()
                    b[u] = action
                    estimates[action] = alternative(sim,b,period)
            rate, reward, _ = sim.advance(a, period)
            path = sim.scenario()
            estimates[int(a[u])] = rate, reward, path
            outcomes = []
            for action in [*candidates,int(a[u])]:
                y, r, h = estimates[action]
                if h != path:
                    raise RuntimeError('Divergent exogenous trajectory')
                outcomes.append([y.sum(), y[u], r[u]])
            rows.append((x,p,a[u],np.array(outcomes),u))
        return [np.stack(v) for v in zip(*rows)]
    finally:
        sim.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',choices=('main','stress'),default='main')
    p.add_argument('--period',type=int,default=10)
    p.add_argument('--windows',type=int,default=24)
    p.add_argument('--layouts',type=int,default=96)
    p.add_argument('--jobs',type=int,default=10)
    p.add_argument('--root',type=Path,default=OUT/'interventions')
    p.add_argument('--candidates',nargs='+',type=int,choices=range(9),default=[8,4,0,1])
    a = p.parse_args()
    if not 1<=a.layouts<=500 or not 1<=a.windows<=30 or a.period<=0:
        p.error('Use up to 500 training layouts and 30 windows per layout')
    a.root.mkdir(parents=True,exist_ok=False)
    seeds = list(range(86000,86000+a.layouts))
    files = (Path(__file__), ROOT/'scripts/peer_features.py')
    hashes = sources(*files)
    write(a.root/'source_sha256.json',hashes)
    write(a.root/'config.json',dict(protocol='peer-interventions-train-v1',panel=a.panel,period=a.period,
        windows=a.windows,seeds=seeds,candidates=a.candidates,
        outcome_columns=['team_mbps','focal_mbps','paper_reward'],last_column_action='greedy'))
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        output = []
        for block in pool.map(generate,[(a.panel,s,a.period,a.windows,a.candidates) for s in seeds]):
            output.append(block)
            if len(output)%16==0:
                print('layouts',len(output),flush=True)
    if sources(*files)!=hashes:
        raise ValueError('Intervention source drift')
    features, paper, action, outcomes, user = map(np.concatenate,zip(*output))
    dst = a.root/'samples.npz'
    np.savez_compressed(dst,features=features,paper=paper,action=action,outcomes=outcomes,user=user)
    delta = outcomes[:,:-1,0]-outcomes[:,[-1],0]
    write(a.root/'completed.json',dict(sha256=digest(dst),cases=len(action),
        hindsight_mbps=float(np.mean(np.maximum(delta.max(1),0.))),
        mean_change_mbps=delta.mean(0).tolist()))


if __name__ == '__main__':
    main()
