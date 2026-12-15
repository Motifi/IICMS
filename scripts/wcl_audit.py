"""Validate the development data lineage before locking the mobility comparison."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.peer_control import digest
from scripts.wcl_data import PLAN, SPEEDS
from scripts.wcl_policy import STUDY, read, resolve_actor
import numpy as np


def verify_manifest(folder):
    metadata = read(folder/'completed.json')
    keys = metadata['hashes']
    if not {'config.json','source_sha256.json'}<=set(keys):
        raise ValueError('Incomplete manifest')
    for k,v in keys.items():
        if digest(folder/k)!=v:
            raise ValueError(f'Changed training input {folder/k}')
    for k,v in read(folder/'source_sha256.json').items():
        if digest(ROOT/k)!=v:
            raise ValueError(f'Changed training implementation {k} for {folder.name}')
    return read(folder/'config.json'),digest(folder/'completed.json')


def check_assignments(scene,expected):
    """Two identical sites per PPO pair. Exactly the fitting set, with no other sites."""
    if (len(scene)*4!=len(expected) or any(len(g)!=8 or g[::2]!=g[1::2] for g in scene)
            or Counter((i,v) for group in scene for i,v in group)!=Counter(map(tuple,expected*2))):
        raise ValueError('MAPPO and response training panels differ')
    for batch in range(0,len(scene),2):
        if sorted(v for group in scene[batch:batch+2] for i,v in group[::2])!=SPEEDS:
            raise ValueError('PPO speed balance differs')


def verify_bank(path,deep):
    cfg,sha = verify_manifest(path)
    expected = [[31500000+i,SPEEDS[i%8]] for i in range(1152)]
    if (cfg['layouts']!=expected or cfg['length']!=24 or cfg['period']!=10 or
            cfg['protocol']!='wcl-paired-bank-v2'):
        raise ValueError('Unexpected intervention bank')
    rows = [json.loads(x) for x in (path/'records.jsonl').read_text(encoding='utf8').splitlines()]
    if sorted([x['layout'],x['speed']] for x in rows)!=expected:
        raise ValueError('Missing training layouts')
    for r in rows:
        if r['steps']!=240 or not (np.asarray(r['peaks']) <= [.200001,4,1.000001,1.000001,.001]).all():
            raise ValueError('Invalid training constraints')
        if deep and digest(path/f"{r['layout']}.npz")!=r['sha256']:
            raise ValueError('Changed training trajectory')
    return cfg,sha,{r['layout']:r['scenario'] for r in rows}


def verify_fit(root,name,bank,bank_sha,seeds,*,paired):
    cfg,sha = verify_manifest(root/name)
    args = cfg['args']
    if (cfg['protocol']!='wcl-response-v2' or cfg['bank']!=bank_sha
            or cfg['train']!=bank['layouts'][:1024] or cfg['diagnostic']!=bank['layouts'][1024:]
            or cfg['radio']!=bank['radio'] or cfg['selection']!='fixed final' or args['seeds']!=seeds
            or (args['epochs'],args['pair'],args['user'])!=((40,.25,2.) if paired else (40,0.,0.))):
        raise ValueError(f'Wrong response fit {name}')
    for s in seeds:
        folder = root/name/str(s)
        record = read(folder/'completed.json')
        if (record['sha256']!=digest(folder/'final.npz') or record['seed']!=s or
                record['metrics']!=read(folder/'history.json')[-1] or record['epochs']!=40):
            raise ValueError('Unverified response weights')
    return sha


def verify_students(root,folders,bank_sha,fit_sha,seeds,kinds):
    labels,dest = folders
    cfg,sha = verify_manifest(root/labels)
    if (cfg['bank']!=bank_sha or cfg['fit']!=fit_sha or cfg['train_pairs']!=24576 or
            cfg['seeds']!=seeds or cfg['options']!=[0,1,4,5,7,8] or cfg['rounds']!=3):
        raise ValueError('Incompatible search labels')
    evidence = {labels:sha}
    for k in kinds:
        folder = root/dest/k
        model,h = verify_manifest(folder)
        if (model['kind']!=k or model['bank']!=bank_sha or model['labels']!=sha or
                model['train_pairs']!=24576 or model['seeds']!=seeds or model['epochs']!=40 or
                model['soft']!=.5 or model['temperature']!=1.):
            raise ValueError('Student supervision mismatch')
        for s in seeds:
            seed = folder/str(s)
            data = read(seed/'completed.json')
            if (data['sha256']!=digest(seed/'final.npz') or data['seed']!=s or
                    data['metrics']!=read(seed/'history.json')[-1]):
                raise ValueError('Student weights mismatch')
        evidence[f'{dest}/{k}'] = h
    return evidence


def verify_adapt(folder,k,bank,fit_sha,scenarios,seeds):
    cfg,h = verify_manifest(folder)
    if (cfg['response']!=fit_sha or cfg['radio']!=bank['radio'] or cfg['selection']!='fixed final'
            or cfg['decisions_per_model']!=49152 or cfg['args']['kinds']!=[k] or cfg['args']['seeds']!=seeds):
        raise ValueError('Unmatched PPO budget or training setting')
    for s in seeds:
        scene = cfg['scene'][str(s)]
        check_assignments(scene,bank['layouts'][:1024])
        path = folder/str(s)/k
        meta = read(path/'completed.json')
        prior = resolve_actor('pair-'+k,s)
        if (cfg['initial'][f'{s}/{k}']!=prior or meta['initial']!=prior['sha256'] or
                meta['windows']!=49152 or digest(path/'history.json')!=meta['history'] or
                digest(path/'final.pt')!=meta['sha256']):
            raise ValueError('Unverified PPO initialization, history or weights')
        history = read(path/'history.json')
        if len(history)!=len(scene):
            raise ValueError('PPO did not finish')
        for j,(row,batch) in enumerate(zip(history,scene),1):
            if (row['update']!=j or row['scenarios']!=[scenarios[i] for i,v in batch[::2]] or
                    not (np.asarray(row['peaks']) <= [.200001,4,1.000001,1.000001,.001]).all()):
                raise ValueError(f'Mismatched rollout or budget in {k}/{s} update {j}')
    return h


def audit(root=STUDY,deep=True):
    seeds = read(PLAN)['training_seeds']
    bank,bank_sha,scenarios = verify_bank(root/'bank',deep)
    evidence = {'bank':bank_sha}
    for key,labels,dest,paired,kinds in [('fit2','labels2','direct2',True,['graph','dense']),
                                         ('mse2','labels-mse2','direct-mse2',False,['graph'])]:
        sha = verify_fit(root,key,bank,bank_sha,seeds,paired=paired)
        evidence[key] = sha
        evidence.update(verify_students(root,(labels,dest),bank_sha,sha,seeds,kinds))
    for kind in ['st','mlp']:
        k = 'adapt-'+kind
        evidence[k] = verify_adapt(root/k,kind,bank,evidence['fit2'],scenarios,seeds)
    return evidence


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
