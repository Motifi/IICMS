"""Paired, causal NC switch deployment with frozen training/validation/development panels."""
import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import astuple, dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from scripts.nc_switch_data import CONFIG, OUT, SPLITS, MENU_NAMES, menu
from scripts.calibrate_hard_qos import FIXED

DEST=OUT/'closed_loop'
PANELS=dict(SPLITS,dev=range(523000,523040))
NETS=('current_mlp','history_mlp','history_transformer')
MAPPO=tuple(f'mappo_{kind}_{seed}' for kind in ('mlp','tf') for seed in (137,251))
METHODS=(*FIXED,*MENU_NAMES[1:],'greedy',*NETS,*('coverage_'+n for n in NETS),*MAPPO)
BUDGETS=(0,10,33,66,100)

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8');tmp.replace(path)

def write_csv(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def make_env(seed):
    env=IICMSMobileDiscreteActionEnv();settings=json.loads(CONFIG.read_text())['environment']
    env.configure(argparse.Namespace(**(settings|dict(seed=seed,ue_speed=15,num_aps=30))))
    return env,env.reset().reshape(30,4,16)

@dataclass(frozen=True)
class Slot:
    sum_mbps:float
    air_mbps:float
    margin_mbps:float
    settled_excess_mbps:float
    throttle_mbps:float
    overloaded_aps:int
    load_max_mbps:float

EYE=np.eye(9)

def step(env,profile):
    nxt=env.step_compact(EYE[profile])[0].reshape(30,4,16);core=env.env;m=core._last_physical_metrics
    r=m['rate']/1e6;air=m['rate_pre']/1e6;S=m['served_by_ap'];ap=r@S;capacity=core.backhaul_caps/(core.paper_parameters.paper_xi*1e6)
    excess=float(np.max(ap-capacity));loss=float(np.sum(air-r))
    if excess>1e-8 or loss < -1e-8:raise ValueError('Inconsistent delivered rates or AP settlement')
    return nxt,Slot(r.sum(),air.sum(),np.min(r-core._rate_req_mbps),excess,loss,int(np.sum(air@S>capacity+1e-8)),ap.max())


def features(obs,req,cap):
    frame=obs[:,-1];ratio=frame[:,0]*100/req;ids=frame[:,11].astype(int)-1;usage=frame[:,6]*100/cap[ids];weak=np.argsort(ratio)[:3]
    return np.concatenate((np.log1p(np.quantile(ratio,[0,.04,.1,.25,.5,.8,.95,1])),np.quantile(usage,[.1,.5,.9,1]),frame[weak,1],usage[weak],np.bincount(ids,minlength=len(cap))[ids[weak]],np.quantile(frame[:,1],[.1,.5,.9])))

class Greedy:
    def __init__(self,cut):
        d=np.load(DEST/'knn.npz');self.x=d['x'];self.std=d['std'];self.harm=d['harm'];self.gain=d['gain'];self.cut=cut

    def rank(self,x):
        dist=np.sum(((self.x-x)/self.std)**2,axis=1);i=np.argpartition(dist,31)[:32];w=1/(dist[i]+.01);w/=w.sum()
        # One observed harm in 32 equal-weight neighbors offsets a 31.25 Mbps gain.
        scores=w@self.gain[i]-1000*(w@self.harm[i]);a=int(np.argmax(scores[1:]))+1
        return a,float(scores[a])

    def __call__(self,obs,req,cap,profiles,labels):
        a,s=self.rank(features(obs,req,cap));return (a if s>self.cut else 0)


def train_greedy():
    rows=[]
    for seed in PANELS['train']:
        with np.load(OUT/'train'/f's{seed}.npz') as d:
            feats=[features(o,d['req'],d['cap']) for o in d['obs']]
            ok=d['feasible'];sr=d['sum_mbps'];rows.append((feats,ok[:,0,None].astype(float)-ok.astype(float),sr-sr[:,0,None]))
    x,harm,gain=map(np.concatenate,zip(*rows));np.savez(DEST/'knn.npz',x=x,std=x.std(0).clip(.02),harm=harm,gain=gain)
    scores=[];knn=Greedy(0.)
    # Exclude own training scene for honest coverage calibration at the training stage.
    size=len(x)//len(rows)
    for i in range(len(rows)):
        keep=np.arange(len(x))//size!=i
        knn.x=x[keep];knn.harm=harm[keep];knn.gain=gain[keep];scores.extend(knn.rank(z)[1] for z in x[~keep])
    cuts={str(b):(1e20 if b==0 else -1e20 if b==100 else float(np.percentile(scores,100-b))) for b in BUDGETS}
    write_json(DEST/'knn_cuts.json',cuts)


def artifacts(method):
    common=[CONFIG,Path(__file__),ROOT/'scripts/nc_switch_data.py',ROOT/'scripts/qos_candidate_radio.py',ROOT/'scripts/calibrate_hard_qos.py',ROOT/'utils/channel_api.py',ROOT/'utils/paper_observation.py']
    common.extend(ROOT/'envs'/f'{n}.py' for n in ('env_iicms_mobile','env_core','paper_reward','paper_downlink','physical_downlink','fronthaul'))
    if method.startswith('greedy'):
        common.extend((DEST/'knn.npz',DEST/'knn_cuts.json'))
        if method=='greedy':common.append(DEST/'greedy_gate.json')
    elif method in MAPPO:
        _,kind,seed=method.split('_');d=OUT/'mappo'/f'{"track_mlp" if kind=="mlp" else "transformer"}_s{seed}'
        common.extend([ROOT/'scripts/nc_switch_mappo.py',ROOT/'scripts/train_qos_mappo.py',ROOT/'configs/nc_switch_study.json',ROOT/'config.py',ROOT/'train_main.py',d/'config.json',d/'actor.pt',d/'gate.json'])
        common.extend(sorted((ROOT/'algorithms').rglob('*.py')))
    elif method in NETS or method.startswith('coverage_'):
        name=method.removeprefix('coverage_');d=OUT/'models';common.extend([ROOT/'scripts/nc_switch_policy.py',d/'frozen.json',d/'protocol.json',*(d/f'{name}_{s}.pt' for s in (211,419))]);
        if method.startswith('coverage_'):common.extend([ROOT/'scripts/nc_switch_coverage.py',OUT/'coverage/frozen.json'])
    elif method not in FIXED and method not in MENU_NAMES:raise ValueError(method)
    return {p.relative_to(ROOT).as_posix():digest(p) for p in common}

def revision(method):return hashlib.sha256(json.dumps(artifacts(method),sort_keys=True).encode()).hexdigest()

@lru_cache(None)
def adapter(method,revision_id):
    if method.startswith('greedy'):
        key=method.split('_')[-1] if method!='greedy' else str(json.loads((DEST/'greedy_gate.json').read_text())['budget']);return Greedy(json.loads((DEST/'knn_cuts.json').read_text())[key])
    if method in FIXED or method in MENU_NAMES:return None
    import torch
    torch.set_num_threads(1)
    if method in MAPPO:
        from scripts import nc_switch_mappo
        return getattr(nc_switch_mappo,method)()
    if method.startswith('coverage_'):
        from scripts.nc_switch_coverage import CoveragePolicy
        p=CoveragePolicy(method.removeprefix('coverage_'))
    else:
        from scripts.nc_switch_policy import SwitchPolicy
        p=SwitchPolicy(method)
    return lambda o,r,c,acts,labels:p.decide(o,r,c,acts)


def collect(task):
    split,seed,method,rev=task;expected=json.dumps([split,seed,method,rev]);path=DEST/split/method/f's{seed}.npz'
    if revision(method)!=rev:raise ValueError('Inputs differ from registered hashes')
    if path.exists():
        with np.load(path) as d:
            if str(d['identity'])!=expected:raise ValueError(f'Stale replay {path}')
        return
    env,obs=make_env(seed);c=env.env;names=list(c.action_names);cap=c.backhaul_caps/1e6;req=c._rate_req_mbps;fn=adapter(method,rev);trace=hashlib.sha256(c.aps_xy.tobytes()+cap.tobytes()+req.tobytes());metrics=[];actions=[];menus=[];ap_slots=[]
    for t in range(200):
        start=perf_counter_ns();idx=-1
        if method in FIXED:profile=np.full(30,names.index(method))
        else:
            profiles,labels=menu(obs,req,cap,names);choice=labels.index(method) if fn is None else fn(obs,req,cap,profiles,labels)
            if np.ndim(choice)==0:
                idx=int(choice)
                if idx<0 or idx>=len(profiles): raise ValueError('Invalid menu index')
                profile=profiles[idx]
            else:profile=np.asarray(choice)
            if profile.shape!=(30,) or not np.issubdtype(profile.dtype,np.integer) or np.any((profile<0)|(profile>=len(names))): raise ValueError('Invalid joint profile')
        elapsed=(perf_counter_ns()-start)/1e6;obs,result=step(env,profile);metrics.append((*astuple(result),elapsed));actions.append(profile.copy());menus.append(idx)
        m=c._last_physical_metrics;ap_slots.append(np.stack([m['offered_load']/1e6,m['effective_load']/1e6]))
        trace.update(c.users_xy.tobytes());trace.update(c._radio.state.tobytes())
    env.close()
    if revision(method)!=rev:raise ValueError('Inputs changed during replay')
    path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix(f'.{os.getpid()}.tmp.npz');np.savez_compressed(tmp,identity=expected,trace=trace.hexdigest(),metrics=metrics,action=actions,action_names=names,menu=menus,ap_offered_settled_mbps=ap_slots,cap_mbps=cap);tmp.replace(path)

def paired_stats(a,base):
    passed=a[:,:,2].min(1)>=0;ref=base[:,:,2].min(1)>=0;good=passed&ref
    delta=(a[:,:,0]-base[:,:,0]).mean(1);idx=np.random.default_rng(50917).integers(0,len(a),(10000,len(a)))
    sampled=good[idx].sum(1);use=sampled>0
    ci_common=np.quantile((delta[idx]*good[idx]).sum(1)[use]/sampled[use],[.025,.975]) if use.any() else ('','')
    return dict(full=int(passed.sum()),lost_nc=int((ref&~passed).sum()),rescued_nc=int((~ref&passed).sum()),common=int(good.sum()),
        common_gain_mbps=delta[good].mean() if good.any() else '',common_gain_lo=ci_common[0],common_gain_hi=ci_common[1],
        all_gain_mbps=delta.mean(),all_gain_lo=np.quantile(delta[idx].mean(1),.025),all_gain_hi=np.quantile(delta[idx].mean(1),.975),
        all_sum_mbps=a[:,:,0].mean(),all_sum_lo=np.quantile(a[:,:,0].mean(1)[idx].mean(1),.025),all_sum_hi=np.quantile(a[:,:,0].mean(1)[idx].mean(1),.975),
        passing_mean_mbps=a[passed,:,0].mean() if passed.any() else '',feasible_slots=int((a[:,:,2]>=0).sum()),max_deficit_mbps=max(0,-a[:,:,2].min()),
        throttled_slots=int((a[:,:,5]>0).sum()),overloaded_ap_slots=int(a[:,:,5].sum()),lost_air_mbps=a[:,:,4].mean(),per_slot_latency_p95_ms=np.percentile(a[:,:,7],95))


def summarize(split,methods):
    rows=[];scenes=[];traces={};bank={}
    for name in dict.fromkeys(('NC',*methods)):
        rev=revision(name);cases=[]
        for seed in PANELS[split]:
            with np.load(DEST/split/name/f's{seed}.npz') as d:
                v=d['metrics'];expected=[split,seed,name,rev];trace=str(d['trace']);actions=d['action'];names=d['action_names']
                if json.loads(str(d['identity']))!=expected or traces.setdefault(seed,trace)!=trace or v.shape!=(200,8) or not np.isfinite(v).all():raise ValueError((name,seed,'identity/trace/shape'))
                if v[:,3].max()>1e-8:raise ValueError('Settled AP load violation')
                counts=np.bincount(actions.ravel(),minlength=len(names));freq={f'share_{action}':n/actions.size for action,n in zip(names,counts)}
                scenes.append(dict(method=name,seed=seed,full=int(v[:,2].min()>=0),all_sum_mbps=v[:,0].mean(),feasible_slots=(v[:,2]>=0).sum(),max_settled_excess_mbps=v[:,3].max(),lost_air_mbps=v[:,4].mean(),**freq));cases.append(v)
        bank[name]=np.stack(cases);rows.append(dict(method=name,**paired_stats(bank[name],bank['NC'])))
    return rows,scenes


def run(split,methods,workers):
    tasks=[(split,s,m,rev) for m in dict.fromkeys(methods) for rev in [revision(m)] for s in PANELS[split]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs=[pool.submit(collect,t) for t in tasks]
        for i,f in enumerate(as_completed(fs),1):
            f.result()
            if i%100==0:print(split,i,'/',len(fs),flush=True)


def freeze():
    reference=OUT/'dev_report/validation_reference.json'
    return dict(methods=list(METHODS),panels={k:list(v) for k,v in PANELS.items()},sources={m:artifacts(m) for m in METHODS},
                validation_reference_sha256=digest(reference),training_selection_sha256=digest(DEST/'training_selection.json'),
                environment='30AP 30UE 15 m/s 200 continuous steps, settled per-UE QoS and per-AP payload, same traces',
                training_selection='Most fully feasible trajectories, most feasible slots, largest delivered sum',
                comparison='NC-passing trajectories lost and rescued, throughput on common passing scenarios; 10000 paired scenario bootstrap')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('train','validate','freeze','dev'));p.add_argument('--workers',type=int,default=6);args=p.parse_args();DEST.mkdir(exist_ok=True,parents=True)
    if args.stage=='train':
        if (DEST/'freeze.json').exists():raise ValueError('Frozen study; training is locked')
        train_greedy();run('train',FIXED,args.workers);rows,scenes=summarize('train',FIXED);best=max(rows,key=lambda r:(r['full'],r['feasible_slots'],r['all_sum_mbps']))
        write_json(DEST/'training_selection.json',dict(method=best['method'],full=best['full'],sum_mbps=best['all_sum_mbps']));write_csv(DEST/'train/summary.csv',rows);write_csv(DEST/'train/scenarios.csv',scenes)
    elif args.stage=='validate':
        if (DEST/'freeze.json').exists():raise ValueError('Frozen study; calibration is locked')
        candidates=tuple(f'greedy_{b}' for b in BUDGETS);run('val',('NC',*candidates),args.workers);scan,_=summarize('val',candidates);scan=scan[1:];best=max(scan,key=lambda r:(-r['lost_nc'],r['full'],r['common_gain_mbps'] if r['common'] else -1e20,-int(r['method'].split('_')[-1])))
        write_json(DEST/'greedy_gate.json',dict(budget=int(best['method'].split('_')[-1]),rule='min lost NC trajectories, max full, max common feasible Mbps gain, min training gate coverage'));write_csv(DEST/'val/greedy_validation.csv',scan)
        run('val',METHODS,args.workers);rows,scenes=summarize('val',METHODS);write_csv(DEST/'val/summary.csv',rows);write_csv(DEST/'val/scenarios.csv',scenes)
    elif args.stage=='freeze':
        from scripts.report_nc_switch_dev import preregister
        preregister();lock=DEST/'freeze.json';registry=freeze()
        if lock.exists() and json.loads(lock.read_text())!=registry:raise ValueError('Freeze conflict')
        write_json(lock,registry)
    else:
        if json.loads((DEST/'freeze.json').read_text())!=freeze():raise ValueError('Confirmation inputs mismatch')
        run('dev',METHODS,args.workers);rows,scenes=summarize('dev',METHODS);write_csv(DEST/'dev/summary.csv',rows);write_csv(DEST/'dev/scenarios.csv',scenes)

if __name__=='__main__': main()

