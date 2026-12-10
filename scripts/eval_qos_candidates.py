"""Causal 200-step replay of frozen QoS intervention policies on independent development scenes."""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns
import csv
import hashlib
import json
import os
import sys
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from scripts.qos_candidate_radio import intervention_targets
from scripts.calibrate_hard_qos import FIXED
from scripts.collect_qos_candidates import CONFIG,OUT,PAIR_ACTIONS,SPLITS

DEST=OUT/'closed_loop'
LEARNED=('threshold','current_mlp','history_mlp','history_transformer')
DEFAULTS=(*FIXED,'greedy','greedy_pair',*LEARNED)

def save_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def features(frame,req,cap,ue,pair):
    ids=frame[:,11:16].astype(int); report=frame[:,0]*100
    pressure=frame[:,6:11]*100/np.maximum(cap[(ids-1).clip(0)],1)
    ratio=np.log1p(report/req); chosen=[ue,*pair]
    return np.concatenate((np.sort(ratio)[:4],ratio[chosen],frame[chosen,1:4].ravel(),pressure[chosen,:3].ravel()))


class Greedy:
    """Rank candidates using outcomes in similar training reports, never live channel outcomes."""
    def __init__(self,pair):
        self.pair=pair
        data=np.load(DEST/'greedy.npz'); self.x=data['x'];self.std=data['std'];self.ok=data['ok'];self.sr=data['sr'];self.base=int(data['base']);self.cut=float(data['cut']);self.count=13 if pair else 9

    def decide(self,x):
        cost=np.sum(((self.x-x)/self.std)**2,axis=1)
        idx=np.argpartition(cost,31)[:32];w=1/(cost[idx]+1e-3);w/=w.sum()
        predicted=w@self.ok[idx,:self.count]; rate=w@self.sr[idx,:self.count]
        risk=1-predicted[self.base]
        # Lexicographic greedy improvement: predicted all-user success, then delivered throughput.
        choice=int(np.lexsort((rate,predicted.round(12)))[-1]) if risk>self.cut else self.base
        return choice,risk,choice!=self.base


def calibrate_greedy():
    rows=[];valid=[]
    for split,store in [('train',rows),('val',valid)]:
        for file in sorted((OUT/split).glob('s*.npz')):
            with np.load(file) as d:
                obs,req,cap,ues,pairs=(d[k] for k in ('obs','req_mbps','cap_mbps','ue','pair_ue'))
                ok=np.concatenate([d['single_feasible'],d['pair_feasible']],axis=1)
                sr=np.concatenate([d['single_sum_mbps'],d['pair_sum_mbps']],axis=1)
                base=list(d['action_names']).index('CB_L5')
                for i in range(len(obs)):store.append((features(obs[i,:,-1],req,cap,ues[i],pairs[i]),ok[i],sr[i]))
    x,ok,sr=map(np.stack,zip(*rows));std=x.std(axis=0).clip(.02); path=DEST/'greedy.npz'
    np.savez(path,x=x,ok=ok,sr=sr,std=std,base=base,cut=-1)
    policy=Greedy(False); scores=sorted((policy.decide(f)[1] for f,y,_ in valid if y[base]),reverse=True)
    np.savez(path,x=x,ok=ok,sr=sr,std=std,base=base,cut=scores[int(len(scores)*.05)])


@lru_cache(None)
def policy(name, revision):
    if name.startswith('greedy'):return Greedy(name=='greedy_pair')
    import torch
    torch.set_num_threads(1)
    if name.startswith('physics_'):
        from scripts.fit_qos_physics import PhysicsPolicy
        return PhysicsPolicy(name.removesuffix('_calibrated'))
    from scripts.fit_qos_candidates import LoadedPolicy
    return LoadedPolicy(name)


def replay_identity(name, aps, seed, index, limit):
    """Bind one result to its execution inputs, including the exact frozen predictor."""
    paths = [Path(__file__), CONFIG, ROOT/'scripts/collect_qos_candidates.py', ROOT/'scripts/qos_candidate_radio.py', ROOT/'scripts/calibrate_hard_qos.py',
             ROOT/'utils/channel_api.py', ROOT/'utils/paper_observation.py']
    paths.extend(ROOT/'envs'/f'{module}.py' for module in ('env_iicms_mobile', 'env_core', 'physical_downlink',
                 'paper_downlink', 'fronthaul', 'paper_reward'))
    if name.startswith('greedy'):
        paths.append(DEST/'greedy.npz')
    elif name not in FIXED:
        paths.append(ROOT/'scripts/fit_qos_candidates.py')
        if name.startswith('physics_'):
            kind=name.removesuffix('_calibrated')
            directory=OUT/(kind if kind=='physics_transformer' else 'physics')
            paths.extend([ROOT/'scripts/fit_qos_physics.py',directory/'cuts.json',
                          directory/f'{kind}_a.pt',directory/f'{kind}_u.pt'])
        else:
            from scripts.fit_qos_candidates import SEEDS
            directory=OUT/'models'
            paths.append(directory/'policy.json')
            if name!='threshold':
                paths.extend(directory/f'{name}_{s}.pt' for s in SEEDS)
    if name.endswith('_calibrated'):
        paths.append(DEST/'train'/f'ap{aps}'/'summary.csv')
    content=[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    revision=hashlib.sha256(json.dumps(content).encode()).hexdigest()
    identity=json.dumps([name,aps,seed,index,limit,revision],separators=(',',':'))
    return identity,revision


def check_identity(data, expected, path):
    if 'identity' not in data or str(data['identity'])!=expected:
        raise ValueError(f'{path}: unverified or stale replay. Use a fresh --run-id for this configuration.')


def collect(task):
    split,a,index,name,limit,start_seed,folder_name=task;seed=start_seed+index
    directory=name if limit is None else f'{name}_budget{limit}'
    path=DEST/folder_name/f'ap{a}'/directory/f's{seed}.npz'
    identity,revision=replay_identity(name,a,seed,index,limit)
    if path.exists():
        with np.load(path) as data:check_identity(data,identity,path)
        return str(path)
    env=IICMSMobileDiscreteActionEnv();environment=json.loads(CONFIG.read_text())['environment']
    env.configure(Namespace(**(environment|dict(ue_speed=15,num_aps=a,seed=seed))))
    obs=env.reset().reshape(30,4,16);core=env.env;req=core._rate_req_mbps;cap=core.backhaul_caps/1e6
    names=core.action_names;base=names.index('CB_L5'); pairs=np.array([[names.index(x),names.index(y)] for x,y in PAIR_ACTIONS]); eye=np.eye(9)
    anchor=base
    if name.endswith('_calibrated'):
        with (DEST/'train'/f'ap{a}'/'summary.csv').open() as stream:
            fixed=[r for r in csv.DictReader(stream) if r['method'] in FIXED]
        if len(fixed)!=len(FIXED): raise ValueError('Nine training fixed methods required for anchor selection')
        best=max(fixed,key=lambda r:(int(r['full']),int(r['feasible_slots']),float(r['sum_mbps'])))
        anchor=names.index(best['method'])
    alg=None if name in FIXED else policy(name,revision);data=[];acts=[];trace=hashlib.sha256();trace.update(core.aps_xy.tobytes());trace.update(cap.tobytes());trace.update(req.tobytes())
    remaining=limit if limit is not None else 6000
    for t in range(200):
        start=perf_counter_ns();act=np.full(30,anchor,dtype=int)
        if name in FIXED:act[:]=names.index(name)
        else:
            sample=(t//10+t%10-4)%60
            ue,pair,_=intervention_targets(obs,req,index,sample)
            if name.startswith('greedy'):choice,_,_=alg.decide(features(obs[:,-1],req,cap,ue,pair))
            elif name.endswith('_calibrated'):choice,_,_=alg.decide(obs,req,cap,ue,base_action=anchor)
            else:choice,_,_=alg.decide(obs,req,cap,ue)
            if choice<9:act[ue]=choice
            else:act[pair]=pairs[choice-9]
            edits=np.count_nonzero(act!=anchor)
            if edits>remaining:act.fill(anchor)
            else:remaining-=edits
        encoded=eye[act];delay=(perf_counter_ns()-start)/1e6
        obs=env.step_compact(encoded)[0].reshape(30,4,16);m=core._last_physical_metrics;r=m['rate']/1e6;load=r@m['served_by_ap'];excess=np.max(load-cap/core.paper_parameters.paper_xi)
        if excess>1e-8:raise AssertionError('AP capacity violated')
        data.append((r.sum(),np.min(r-req),delay,np.sum(act!=anchor),excess));acts.append(act)
        trace.update(core.users_xy.tobytes());trace.update(core._radio.state.tobytes())
    env.close()
    if replay_identity(name,a,seed,index,limit)[0]!=identity:raise RuntimeError('Replay inputs changed during execution')
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(f'.{os.getpid()}.tmp.npz');np.savez_compressed(tmp,identity=identity,metrics=np.array(data),action=acts,trace=trace.hexdigest());tmp.replace(path)
    return str(path)


def main():
    parser=ArgumentParser(description=__doc__);parser.add_argument('--aps',type=int,nargs='+',default=[30]);parser.add_argument('--split',choices=('train','dev'),default='dev');parser.add_argument('--methods',nargs='+',default=DEFAULTS);parser.add_argument('--workers',type=int,default=4);parser.add_argument('--calibrate-greedy',action='store_true');parser.add_argument('--summary',action='store_true');parser.add_argument('--edit-limit',type=int);parser.add_argument('--start-seed',type=int);parser.add_argument('--count',type=int);parser.add_argument('--run-id');args=parser.parse_args();DEST.mkdir(parents=True,exist_ok=True)
    if args.calibrate_greedy:calibrate_greedy()
    start_seed=args.start_seed if args.start_seed is not None else SPLITS[args.split][0]
    count=args.count if args.count is not None else SPLITS[args.split][1]
    folder_name=args.split if args.start_seed is None and args.count is None else f'{args.split}_{start_seed}_{count}'
    if args.run_id:
        if not args.run_id.replace('_','').replace('-','').isalnum():parser.error('--run-id must be alphanumeric with optional hyphens or underscores')
        folder_name+=f'__{args.run_id}'
    if args.summary:summarize(args.aps,folder_name,count,start_seed);return
    tasks=[(args.split,a,i,name,args.edit_limit,start_seed,folder_name) for name in args.methods for a in args.aps for i in range(count)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(collect,k) for k in tasks]
        for n,f in enumerate(as_completed(fs),1):
            f.result()
            if n%20==0:print(n,'/',len(fs),flush=True)
    summarize(args.aps,folder_name,count,start_seed)


def summarize(aps,split,count,start_seed):
    for a in aps:
        folder=DEST/split/f'ap{a}';rows=[];summary=[];traces={}
        for method in sorted(p for p in folder.iterdir() if p.is_dir()):
            files=sorted(p for p in method.glob('s*.npz') if p.stem[1:].isdigit())
            seeds={int(p.stem[1:]) for p in files};expected=set(range(start_seed,start_seed+count))
            if seeds-expected:raise ValueError(f'Unexpected scenario in {method}')
            if seeds!=expected:continue
            name,sep,number=method.name.rpartition('_budget')
            name,limit=(name,int(number)) if sep else (method.name,None)
            cases=[]
            for file in files:
                seed=int(file.stem[1:])
                with np.load(file) as d:
                    check_identity(d,replay_identity(name,a,seed,seed-start_seed,limit)[0],file)
                    v=d['metrics'];trace=str(d['trace'])
                if traces.setdefault(seed,trace)!=trace:raise ValueError(f'Unpaired trace at seed {seed}')
                if method.name in FIXED: v[:,3]=0 # No online edits for a homogeneous fixed policy.
                feasible=v[:,1]>=0
                row=dict(method=method.name,seed=seed,sum_mbps=v[:,0].mean(),feasible_slots=int(feasible.sum()),full=int(feasible.all()),max_deficit=max(0,-v[:,1].min()),edited_steps=int((v[:,3]>0).sum()),edits=int(v[:,3].sum()),latency_ms=v[:,2].mean(),max_settled_excess=v[:,4].max());rows.append(row);cases.append(v)
            v=np.stack(cases);ok=v[:,:,1]>=0;full=ok.all(axis=1)
            summary.append(dict(method=method.name,scenes=len(v),sum_mbps=v[:,:,0].mean(),feasible_slots=ok.sum(),full=full.sum(),passing_mean_mbps=v[full,:,0].mean() if full.any() else '',edited_slots=(v[:,:,3]>0).sum(),changes=v[:,:,3].sum(),latency_ms=np.mean(v[:,:,2]),p95_ms=np.quantile(v[:,:,2],.95),max_deficit=max(0,-v[:,:,1].min())))
        save_csv(folder/'summary.csv',summary);save_csv(folder/'scenarios.csv',rows)
        if split!='train':paired_report(folder,summary)


def paired_report(folder,summary):
    rng=np.random.default_rng(183406)
    bank={r['method']:np.stack([np.load(p)['metrics'] for p in sorted(p for p in (folder/r['method']).glob('s*.npz') if p.stem[1:].isdigit())]) for r in summary}
    cases=len(next(iter(bank.values())));idx=rng.integers(0,cases,(10000,cases));rows=[]
    for name,v in bank.items():
        if name in FIXED:continue
        refs=['NC'] if '_calibrated' in name else ['CB_L5','current_mlp_budget10' if name.endswith('_budget10') else 'current_mlp']
        for ref in refs:
            if ref not in bank or ref==name:continue
            r=bank[ref];ok=v[:,:,1]>=0;ref_ok=r[:,:,1]>=0
            row=dict(method=name,reference=ref,repairs=int((ok&~ref_ok).sum()),harms=int((~ok&ref_ok).sum()))
            for key,diff in [('feasible_steps_per_scene',ok.sum(1)-ref_ok.sum(1)),('feasible_trajectory_fraction',ok.all(1)*1.-ref_ok.all(1)),('delivered_mbps',(v[:,:,0]-r[:,:,0]).mean(1))]:
                row[key]=diff.mean();row[key+'_lo'],row[key+'_hi']=np.quantile(diff[idx].mean(1),[.025,.975])
            rows.append(row)
    if rows: save_csv(folder/'paired.csv',rows)

if __name__=='__main__':main()





