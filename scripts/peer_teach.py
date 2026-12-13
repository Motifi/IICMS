"""Training-only greedy trajectories for the macro decision study."""
import argparse
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.peer_control import OUT, Window, baseline, original_obs, write, sources, digest
from scripts.peer_features import tokens
import numpy as np


def collect(task):
    panel, seed, period, count = task
    sim = Window(panel, seed, period*count)
    frames = []
    try:
        for i in range(count):
            a = baseline(sim.c,'greedy')
            frames.append((original_obs(sim.c), tokens(sim.c), a))
            sim.advance(a, period)
        return tuple(np.stack(x) for x in zip(*frames))
    finally:
        sim.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=OUT/'teacher')
    p.add_argument('--panel',choices=('main','stress'),default='main')
    p.add_argument('--period',type=int,default=10)
    p.add_argument('--count',type=int,default=30)
    p.add_argument('--layouts',type=int,default=192)
    p.add_argument('--jobs',type=int,default=12)
    a = p.parse_args()
    if not 1 <= a.layouts <= 1000 or min(a.period,a.count,a.jobs)<=0:
        p.error('Positive counts and at most 1000 training scenes required')
    seeds = list(range(75000,75000+a.layouts))
    a.root.mkdir(parents=True,exist_ok=False)
    config = dict(protocol='peer-control-teacher-v1', teacher='greedy', seeds=seeds,
                  panel=a.panel, period=a.period, count=a.count)
    files = (Path(__file__), ROOT/'scripts/peer_features.py')
    hashes = sources(*files)
    write(a.root/'source_sha256.json',hashes)
    write(a.root/'config.json',config)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        samples = []
        for r in pool.map(collect, [(a.panel,s,a.period,a.count) for s in seeds]):
            samples.append(r)
            if len(samples)%32 == 0:
                print('layouts',len(samples),flush=True)
    if sources(*files)!=hashes:
        raise ValueError('Teacher source drift')
    obs, features, actions = [np.concatenate(x) for x in zip(*samples)]
    path = a.root/'teacher.npz'
    np.savez_compressed(path, paper=obs, features=features, actions=actions)
    write(a.root/'completed.json', dict(sha256=digest(path),counts=np.bincount(actions.ravel(),minlength=9).tolist()))


if __name__=='__main__':
    main()
