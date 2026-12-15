"""Offline ranking diagnostics for two fitted responses on the same 128 held-out layouts."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np

from scripts.peer_control import digest, sources, write
from scripts.wcl_data import CONTEXT, PLAN, RADIO_FILES, SPEEDS
from scripts.wcl_policy import read, resolve_response, STUDY
from scripts.wcl_stats import ci, csv_table
from scripts.wcl_value import State, Utility


def ranking(truth,estimate):
    """Per-pair outcome under the binary plug-in choice, in Mbps."""
    if truth.shape!=estimate.shape or not (np.isfinite(truth).all() and np.isfinite(estimate).all()):
        raise ValueError('Unaligned delivered-rate changes')
    gain = np.where(estimate>0.,truth,0.)
    missed = np.maximum(truth,0.)-gain
    if np.any(missed>np.abs(truth-estimate)+1.e-8):
        raise ValueError('Inconsistent binary regret')
    return dict(gain=gain,regret=missed,absolute_error=np.abs(estimate-truth),
                squared_error=(estimate-truth)**2,positive=(estimate>0.).astype(float))


def resample(paired,ordinary,seed,draws):
    """Crossed resampling over model seeds and whole layouts, stratified by speed.

    All 24 observations from a layout stay together. Input arrays are ordered
    [training seed, layout] with each successive group of 8 covering all speeds.
    """
    if paired.shape!=ordinary.shape or paired.ndim!=2 or paired.shape[1]%len(SPEEDS):
        raise ValueError('Expected aligned, balanced diagnostic layouts')
    s,l = paired.shape
    rng = np.random.default_rng(seed)
    k = len(SPEEDS)
    def weights(n,r):
        return rng.multinomial(n,np.full(n,1/n),r)
    def accumulate(x,u,v):
        return np.einsum('ij,ja,ia->i',u,x,v,optimize=True)/(s*l)
    out = []
    for begin in range(0,draws,1024):
        n = min(draws-begin,1024)
        u = weights(s,n)
        v = np.stack([weights(l//k,n) for _ in range(k)],-1).reshape(n,l)
        out.append(np.stack([accumulate(x,u,v) for x in (paired,ordinary)]))
    return np.concatenate(out,1)


def compare(scores,seed=261215,draws=50000):
    rows = []
    for name in scores['fit2']:
        x,y = [scores[key][name].mean(2) for key in ('fit2','mse2')]
        means = np.array([x.mean(),y.mean()])
        replicas = resample(x,y,seed,draws)
        label = name
        if name=='squared_error':
            label = 'delta_rmse'
            means,replicas = np.sqrt(means),np.sqrt(replicas)
        rows.append(dict(metric=label,paired=float(means[0]),ordinary=float(means[1]),
                         **ci('difference',means[0]-means[1],replicas[0]-replicas[1])))
    return rows


def run(out):
    root = STUDY/'bank'
    cfg = read(root/'config.json')
    expected = [[31501024+i,SPEEDS[i%8]] for i in range(128)]
    if cfg['layouts'][1024:]!=expected or cfg['length']!=24:
        raise ValueError('Unexpected diagnostic split')
    headers = {x['layout']:x for x in map(json.loads,(root/'records.jsonl').read_text().splitlines())}
    seeds = read(PLAN)['training_seeds']
    models = {}
    for key in ('fit2','mse2'):
        allocation = read(STUDY/key/'config.json')
        if (allocation['diagnostic']!=expected or allocation['bank']!=digest(root/'completed.json')
                or set(i for i,v in expected)&set(i for i,v in allocation['train'])):
            raise ValueError('Training and diagnostic data must be disjoint')
        models[key] = []
        for s in seeds:
            ref = resolve_response(key,s)
            models[key].append(Utility(ROOT/ref['path'],ref['sha256']))
    labels,counts = [],[]
    prediction = {key:[] for key in models}
    for i,v in expected:
        path = root/f'{i}.npz'
        if digest(path)!=headers[i]['sha256']:
            raise ValueError('Diagnostic data drift')
        with np.load(path,allow_pickle=False) as files:
            a = dict(files)
        state = State({k:a[k] for k in CONTEXT},cfg['radio']['taps'])
        labels.append((a['other'].astype(float)-a['outcome']).sum(1))
        counts.append((a['action']!=a['alt']).sum(1))
        for key,series in models.items():
            diff = [(m(state,a['alt']).astype(float)-m(state,a['action'])).sum(1) for m in series]
            prediction[key].append(np.stack(diff))
    truth = np.stack(labels)
    pred = {k:np.stack(v,1) for k,v in prediction.items()}
    scores = {k:ranking(np.broadcast_to(truth,x.shape),x) for k,x in pred.items()}
    rows = compare(scores)
    counts = np.stack(counts)
    splits = []
    for label,mask in [('all',np.ones_like(truth,bool)),('one',counts==1),('two',counts==2)]:
        for key,x in pred.items():
            splits.append(dict(arms=label,model=key,pairs=int(mask.sum()),
                best_binary=float(np.maximum(truth[mask],0.).mean()),
                **{k:float(z[:,mask].mean()) for k,z in scores[key].items()}))
    if not np.isin(counts,[1,2]).all() or truth.shape!=(128,24):
        raise ValueError('Invalid paired interventions')
    out.mkdir(parents=True,exist_ok=False)
    csv_table(out/'contrasts.csv',rows)
    csv_table(out/'subgroups.csv',splits)
    np.savez_compressed(out/'decisions.npz',truth=truth,changed=counts,**pred)
    write(out/'config.json',dict(protocol='wcl-pair-diagnostic-v2',layouts=expected,seeds=seeds,
        bootstrap=dict(draws=50000,seed=261215,units='seed and layout, stratified by speed'),
        inputs={k:digest(STUDY/k/'completed.json') for k in ('bank',*models)}))
    write(out/'source_sha256.json',sources(PLAN,*RADIO_FILES,Path(__file__),*(
        ROOT/f'scripts/wcl_{name}.py' for name in ('data','value','policy','stats','eval'))))
    write(out/'completed.json',dict(hashes={f.name:digest(f) for f in out.iterdir() if f.is_file()}))
    for row in rows:
        print(row)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    run(parser.parse_args().root)
