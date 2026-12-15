"""Single-process, batch-one CPU timing on common, arrived development reports.

Each sample is a joint action for all 30 users. The radio timings cover the
extra deployed AP computations in the background method, excluding channel
simulation, propagation, queues and rate measurement. All APs run serially
in one vectorized calculation. These are host timings, not device deadlines.
"""
import argparse
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.peer_control import digest,write
from scripts.wcl_eval import build,code
from scripts.wcl_heterogeneous import configure
from scripts.wcl_sensitivity import request
from scripts.wcl_policy import radio,read
from scripts.wcl_inertia import controller
from scripts.wcl_window import StudyWindow,affinity
import numpy as np


def timing(x):
    values = np.asarray(x)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all() or np.min(values)<0:
        raise ValueError('Expected nonnegative duration samples')
    return dict(n=len(values),mean_ms=float(values.mean()),p50_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values,95)),p99_ms=float(np.percentile(values,99)),
                max_ms=float(values.max()),over_10ms=float((values>10.).mean()),
                over_100ms=float((values>100.).mean()))


def profile(obj,key,log):
    original = getattr(obj,key)
    def timed(*args):
        t = perf_counter_ns()
        answer = original(*args)
        log.append((perf_counter_ns()-t)*1e-6)
        return answer
    setattr(obj,key,timed)


def run(a):
    if a.affinity and affinity()!=a.affinity:
        raise ValueError('Host CPU mask mismatch')
    extra = [Path(__file__)]
    before = code(extra)
    cfg = build('development',read(a.recipes),a.layouts,a.speeds,[a.seed],a.steps,profile=a.profile)
    arms = cfg['arms']
    names = [x['name'] for x in arms]
    background = next(x for x in arms if x['name']==a.background)
    cfg.update(background=a.background,affinity=affinity(),cpu=platform.processor(),os=platform.platform(),
               thread_env={key:os.getenv(key) for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS')},
               warmup=a.warmup, order_seed=316, unit='milliseconds per joint invocation')
    a.root.mkdir(exist_ok=False,parents=True)
    write(a.root/'config.json',cfg)
    write(a.root/'source_sha256.json',before)
    rng = np.random.default_rng(cfg['order_seed'])
    trials = {}
    forecast,beams,prices,rotation = [],[],[],[]
    for layout in a.layouts:
        for speed in a.speeds:
            actors = [controller(arm) for arm in arms]
            w = StudyWindow('main',layout,a.steps,speed,radio(background['radio']))
            try:
                configure(w,layout,speed,a.profile,background['predictor'])
                if w.radio.forecast:
                    profile(w.radio.forecast,'observe',forecast)
                if w.radio.beam_policy:
                    profile(w.radio.beam_policy,'compute',beams)
                    profile(w.radio.beam_policy,'announce',prices)
                local = np.empty((a.steps//10,len(arms)))
                for j in range(len(local)):
                    order = rng.permutation(len(arms))
                    rotation.append(order)
                    for k in order:
                        started = perf_counter_ns()
                        action = request(actors[k],w.c,arms[k])
                        local[j,k] = (perf_counter_ns()-started)*1e-6
                        if names[k]==a.background:
                            chosen = action
                    w.step(chosen)
                trials[f'{layout}-{speed}'] = local
            finally:
                w.close()
    all_ms = np.stack(list(trials.values()))
    decisions = {name:timing(all_ms[:,a.warmup:,k].ravel()) for k,name in enumerate(names)}
    startup = {name:timing(all_ms[:,:a.warmup,k].ravel()) for k,name in enumerate(names)}
    fast = dict(forecast_4_blocks=np.array(forecast),beams_1_block=np.array(beams),
                price_1_decision=np.array(prices))
    count = len(trials)*a.steps
    if (len(forecast) not in (0,count) or len(beams) not in (0,4*count) or len(prices) not in (0,count//10)):
        raise ValueError('Incomplete measurements')
    np.savez_compressed(a.root/'samples.npz',**trials,**fast,rotation=np.asarray(rotation))
    if before!=code(extra):
        raise ValueError('Timing code drift')
    result = dict(decisions=decisions,startup=startup,radio={k:timing(v) for k,v in fast.items() if len(v)},
                  hashes={k:digest(a.root/k) for k in ('config.json','source_sha256.json','samples.npz')})
    write(a.root/'timing.json',result)
    print('policy / median / 95th / 99th (ms)')
    for name,row in decisions.items():
        print(name,*[round(row[k],4) for k in ('p50_ms','p95_ms','p99_ms')])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--recipes',required=True,type=Path)
    p.add_argument('--background',required=True)
    p.add_argument('--layouts',nargs='+',type=int,default=[87501,87509,87519,87520])
    p.add_argument('--speeds',nargs='+',type=int,default=[3,15,30])
    p.add_argument('--seed',type=int,default=827)
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--affinity',type=int)
    p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--profile',choices=['base','mixed96','dense96'],default='base')
    a = p.parse_args()
    if not 0<a.warmup<a.steps//10:
        p.error('Expected both warm-up and timed calls')
    run(a)
