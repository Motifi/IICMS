"""Fit state-conditional benefits of local policy changes on training layouts only."""
import argparse
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.peer_control import OUT, write, digest, sources
import numpy as np
import torch
from torch import nn


def changes(outcomes):
    """Difference from the same UE's behavior action under the same exogenous realization."""
    return outcomes[:,:-1,0] - outcomes[:,[-1],0]


def estimator(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,outputs))


def regress(x,delta,train,seed):
    torch.manual_seed(seed)
    model = estimator(x.shape[1],delta.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.02)
    for _ in range(30):
        for ix in torch.randperm(train).split(128):
            loss = nn.functional.smooth_l1_loss(model(x[ix]),delta[ix]/10.,beta=.5)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


def transform(x, mean, std):
    return ((x.flatten(1)-mean)/std).clamp(-4.,4.)


def score(models, x):
    with torch.no_grad():
        return torch.stack([m(x) for m in models]).mean(0)*10


def diagnose(estimate, actual, behavior, candidates, margin):
    """Fall back to the causal behavior when predicted improvement is insufficient."""
    high, j = estimate.max(1)
    switch = (high>margin)&(candidates[j]!=behavior)
    improvement = actual.gather(1,j[:,None]).flatten()*switch
    return dict(mean_mbps=improvement.mean().item(),switches=switch.sum().item(),
                wins=(improvement>0).sum().item(),losses=(improvement<0).sum().item(),
                count=len(behavior))


def fit(args):
    path = args.data/'samples.npz'
    info = json.loads((args.data/'config.json').read_text())
    if (digest(path) != json.loads((args.data/'completed.json').read_text())['sha256'] or
            not set(info['seeds'])<=set(range(86000,86500)) or info['protocol']!='peer-interventions-train-v1'):
        raise ValueError('Invalid training intervention data')
    if not 0<args.holdout<len(info['seeds']):
        raise ValueError('Reserve complete layouts for the diagnostic')
    with np.load(path) as data:
        delta = torch.as_tensor(changes(data['outcomes']),dtype=torch.float32)
        behavior = torch.as_tensor(data['action'])
        inputs = {k:torch.as_tensor(data[k]) for k in ('features','paper')}
    count = (len(info['seeds'])-args.holdout)*info['windows']
    if len(delta)!=len(info['seeds'])*info['windows']:
        raise ValueError('Incomplete labels')
    args.root.mkdir(parents=True,exist_ok=False)
    config = dict(protocol='peer-credit-v1',source=info,sha256=digest(path),seed=args.seed,
                  ensemble=args.ensemble,train_count=count,heldout_layouts=args.holdout)
    write(args.root/'config.json',config)
    write(args.root/'source_sha256.json',sources(Path(__file__),ROOT/'scripts/peer_interventions.py',
                                             ROOT/'scripts/peer_features.py'))
    result = {}
    cand = torch.tensor(info['candidates'])
    for key,X in inputs.items():
        raw = X.flatten(1)
        mean = raw[:count].mean(0)
        std = raw[:count].std(0,unbiased=False).clamp_min(.01)
        x = transform(X,mean,std)
        models = [regress(x,delta,count,args.seed+i) for i in range(args.ensemble)]
        pred = score(models,x[count:])
        result[key] = {str(m):diagnose(pred,delta[count:],behavior[count:],cand,m) for m in [0.,1.,2.,4.]}
        print(key,result[key],flush=True)
        torch.save(dict(mean=mean,std=std,models=[m.state_dict() for m in models],candidates=cand),
                   args.root/(key+'.pt'))
    write(args.root/'summary.json',result)


def load_estimator(path):
    data = torch.load(path,map_location='cpu',weights_only=True)
    models = []
    for state in data['models']:
        model = estimator(len(data['mean']),len(data['candidates']))
        model.load_state_dict(state)
        models.append(model.eval())
    return lambda x:score(models,transform(x,data['mean'],data['std'])),data['candidates']


def improved_labels(folder, teacher, features, actions, margin):
    """Use estimated intervention gains only for imitation targets, never in the actor."""
    meta = json.loads((folder/'config.json').read_text())
    src = meta['source']
    if (meta['protocol']!='peer-credit-v1' or src['panel']!=teacher['panel'] or
            src['period']!=teacher['period'] or not set(src['seeds'])<=set(range(86000,86500))
            or not np.isfinite(margin) or margin<0):
        raise ValueError('Invalid intervention protocol')
    with torch.random.fork_rng(devices=[]):
        predict, cand = load_estimator(folder/'features.pt')
    if cand.tolist()!=src['candidates']:
        raise ValueError('Action order mismatch')
    x = torch.as_tensor(features).flatten(0,1)
    gains = torch.cat([predict(t) for t in x.split(4096)])
    value, index = gains.max(1)
    proposed = cand[index].numpy().reshape(actions.shape)
    return np.where(value.numpy().reshape(actions.shape)>margin,proposed,actions)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=OUT/'credit')
    parser.add_argument('--data',type=Path,default=OUT/'interventions')
    parser.add_argument('--ensemble',type=int,default=5)
    parser.add_argument('--seed',type=int,default=827)
    parser.add_argument('--holdout',type=int,default=16)
    torch.set_num_threads(1)
    fit(parser.parse_args())
