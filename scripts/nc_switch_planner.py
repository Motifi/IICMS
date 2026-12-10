"""Causal two-UE search with an exact sparse evaluation of the paper fast layer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from envs.physical_downlink import Schedule
from envs.paper_torch import paper_radio_slots
from scripts.nc_switch_data import CONFIG, OUT, menu
from scripts.nc_switch_equivalence import signature
from scripts.probe_paper_causal_channel_search import action_menu, draw_channels
from scripts.eval_nc_switch import make_env, step

REG = ROOT/'configs/nc_switch_planner.json'
PLAN = json.loads(REG.read_text())
DEST = OUT/'planner'


def choose_pair(obs,req,profiles,labels,nc):
    latest = obs[:,-1]
    ids = latest[:,11:].astype(int)
    pool = np.flatnonzero(profiles[labels.index('strong6_CB_L2')]!=nc)
    ratio = latest[:,0]*100 / req
    def rank(pair):
        a,b=pair
        reciprocal = ids[a,0] in ids[b] and ids[b,0] in ids[a]
        return reciprocal,min(ratio[a],ratio[b]),-a,-b
    return tuple(max(itertools.combinations(pool,2),key=rank))


def alternatives(core,pair):
    names=core.action_names
    nc=names.index('NC')
    size=np.array([0 if n=='NC' else int(n.split('_L')[1]) for n in names])
    pairs=sorted(itertools.product(range(len(names)),repeat=2),
                 key=lambda p: (sum(a!=nc for a in p),sum(size[a] for a in p),p))
    joint=np.full((len(pairs),core.agent_num),nc,dtype=int)
    joint[:,list(pair)]=np.asarray(pairs)
    rows=np.arange(core.agent_num)
    geometry=tuple(field[joint,rows] for field in action_menu(core))
    return joint,geometry


def normalize(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>0)


def sparse_rates(estimated,actual,geometry,pair,radio):
    """Return delivered Mbps for [all actions, draws, UEs] with no approximate PHY."""
    modes,all_serving,protect=geometry
    first_by_key={}
    representative=[]
    inverse=[]
    for i,schedule in enumerate(zip(modes,all_serving,protect)):
        key=signature(Schedule(*schedule))
        if key not in first_by_key:
            first_by_key[key]=len(representative)
            representative.append(i)
        inverse.append(first_by_key[key])
    serving=all_serving[representative]
    neighbors=serving @ (serving|protect[representative]).transpose(0,2,1)
    users=np.arange(serving.shape[1])
    neighbors[:,users,users]=False
    neighbors[modes[representative]==2]=False
    if np.any(modes[0]!=2) or np.any(all_serving[0].sum(-1)!=1):
        raise ValueError('First candidate must be all NC')
    background=np.ones(len(users),dtype=bool)
    background[list(pair)]=False
    if np.any(modes[:,background]!=2) or np.any(all_serving[:,background]!=all_serving[0,background]):
        raise ValueError('Only the nominated pair can change its transmission')
    primary=all_serving[0].argmax(-1)
    directions=normalize(estimated[:,users,primary,:])
    nc_gain=abs(np.einsum('drjk,djk->drj',actual[:,:,primary,:].conj(),directions))**2
    # Unmodified NC beams change amplitude when the AP stream counts change.
    fixed_gain=np.einsum('drj,ja->dra',nc_gain[:,:,background],all_serving[0,background])
    shares=radio.power/serving.sum(axis=1).clip(min=1)
    total=np.einsum('dra,ca->cdr',fixed_gain,shares)
    signal=nc_gain[:,users,users][None,:,:]*shares[:,None,primary]
    directions_scored=0
    for u in pair:
        groups={}
        for i,(ap,leak) in enumerate(zip(serving[:,u],neighbors[:,u])):
            groups.setdefault((tuple(np.flatnonzero(ap)),tuple(np.flatnonzero(leak))),[]).append(i)
        for (aps,receivers),indices in groups.items():
            aps=np.array(aps,dtype=int)
            desired=estimated[:,u,aps,:].reshape(len(estimated),-1)
            if receivers:
                links=estimated[:,receivers][:,:,aps,:].reshape(len(estimated),len(receivers),-1)
                gram=links.transpose(0,2,1) @ links.conj()
                d=np.arange(gram.shape[-1])
                gram[:,d,d]+=radio.noise
                desired=np.linalg.solve(gram,desired[...,None])[...,0]
            direction=normalize(desired).reshape(len(estimated),len(aps),-1)
            radiated=(abs(direction)**2).sum(-1)
            offer=shares[np.ix_(indices,aps)][:,None,:]
            quot=np.divide(offer,radiated[None,:,:],where=radiated[None,:,:]>0,
                           out=np.full((len(indices),len(estimated),len(aps)),np.inf))
            scale=quot.min(-1)
            scale[~np.isfinite(scale)]=0
            field=np.einsum('drak,dak->dra',actual[:,:,aps,:].conj(),direction)
            receive=(abs(field)**2).sum(-1)[None,:,:]*scale[:,:,None]
            total[indices]+=receive
            signal[indices,:,u]=receive[:,:,u]
        directions_scored+=len(groups)
    sinr=signal/(np.maximum(total-signal,0)+radio.noise)
    air=radio.bandwidth/1e6*np.log2(1+sinr)
    offered=np.einsum('cdu,cua->cda',air,serving)
    cap=radio.capacity/(1e6*radio.params.paper_xi)
    ap_scale=np.minimum(1.,np.divide(cap,offered,out=np.ones_like(offered),where=offered>0))
    factors=np.where(serving[:,None,:,:],ap_scale[:,:,None,:],1.).min(axis=-1)
    return (air*factors)[inverse],len(representative),directions_scored


def reference_rates(estimated,actual,geometry,radio):
    reps,draws=len(geometry[0]),len(estimated)
    # Bounded batches also support CPU-only workstations.
    output=[]
    for start in range(0,reps,10):
        geom=[np.repeat(a[start:start+10],draws,axis=0) for a in geometry]
        count=len(geom[0])//draws
        result=paper_radio_slots(np.tile(estimated,(count,1,1,1)),np.tile(actual,(count,1,1,1)),
              *geom,np.tile(radio.capacity,(count*draws,1)),radio.power,radio.noise,
              radio.bandwidth,radio.params.paper_xi,'cpu')
        output.append(result[5].reshape(count,draws,-1)/1e6)
    return np.concatenate(output)


def choose(rates,req,weak,guarded):
    valid=np.ones(len(rates),dtype=bool)
    if guarded:
        all_ok=(rates>=req).all(axis=-1)
        valid &= (all_ok|~all_ok[0]).all(axis=1)
        floor=np.minimum(rates[0,:,weak].T,4*req[weak])
        valid &= (rates[:,:,weak]>=floor[None,:,:]-1e-9).all(axis=(1,2))
    if not valid[0]:
        raise AssertionError('NC must satisfy its own guard')
    expected=rates.sum(axis=-1).mean(axis=-1)
    return int(np.flatnonzero(valid & (expected>=expected[valid].max()-1e-7))[0])


def run_scene(task):
    seed,method=task
    torch.set_num_threads(1)
    env,obs=make_env(seed)
    core=env.env
    names=core.action_names
    req,cap=core._rate_req_mbps,core.backhaul_caps/1e6
    nc=names.index('NC')
    data=[]
    trace=hashlib.sha256(core.aps_xy.tobytes()+req.tobytes()+cap.tobytes())
    comparisons=[]
    try:
        for t in range(PLAN['steps']):
            profiles,labels=menu(obs,req,cap,names)
            count=beams=0
            if method in ('NC','strong3_CB_L2'):
                joint=profiles[labels.index(method)]
            else:
                if core._radio_report.ready_at>core._radio.time+1e-9:
                    raise ValueError('Attempted to use an unarrived report')
                rng=np.random.default_rng([527881,seed,t])
                estimate,actual=draw_channels(core._radio_report,core.antennas_per_ap,PLAN['draws'],rng)
                pair=choose_pair(obs,req,profiles,labels,nc)
                tic=perf_counter()
                joint_bank,geom=alternatives(core,pair)
                rates,count,beams=sparse_rates(estimate,actual,geom,pair,core._radio)
                elapsed=perf_counter()-tic
                weak=np.argsort(obs[:,-1,0]*100/req,kind='stable')[:3]
                choice=choose(rates,req,weak,method=='guarded_search')
                joint=joint_bank[choice]
                if method=='guarded_search' and t in (4,104):
                    tic=perf_counter()
                    _,base_geom=alternatives(core,pair)
                    full=reference_rates(estimate,actual,base_geom,core._radio)
                    full_elapsed=perf_counter()-tic
                    np.testing.assert_allclose(rates,full,rtol=1e-8,atol=1e-6)
                    if choose(full,req,weak,True)!=choice:
                        raise ValueError('Reference search selected a different tie-broken action')
                    comparisons.append(dict(step=t,error_mbps=float(abs(full-rates).max()),
                         sparse_ms=elapsed*1000,full_ms=full_elapsed*1000))
            obs,item=step(env,joint)
            data.append((item.sum_mbps,item.margin_mbps,np.sum(joint!=nc),count,beams))
            trace.update(core.users_xy.tobytes())
            trace.update(core._radio.state.tobytes())
    finally:
        env.close()
    d=np.asarray(data)
    return dict(scene=seed,method=method,trace=trace.hexdigest(),sum_mbps=d[:,0].mean(),
                passing_slots=int((d[:,1]>=0).sum()),full=int((d[:,1]>=0).all()),ue_edits=int(d[:,2].sum()),
                unique_mean=d[:,3].mean(),direction_groups=d[:,4].mean()),comparisons


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=4)
    opt=p.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    protocols={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (REG,CONFIG,Path(__file__),ROOT/'scripts/nc_switch_equivalence.py',
                         ROOT/'scripts/nc_switch_data.py',ROOT/'scripts/probe_paper_causal_channel_search.py')}
    manifest=DEST/'registration.json'
    if manifest.exists() and json.loads(manifest.read_text())!=protocols:
        raise ValueError('Planner registration has changed; preserve the existing study separately')
    manifest.write_text(json.dumps(protocols,indent=2))
    seeds=range(PLAN['seeds'][0],PLAN['seeds'][1]+1)
    jobs=itertools.product(seeds,PLAN['methods'])
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        results=list(pool.map(run_scene,jobs))
    rows=[r for r,_ in results]
    for seed in seeds:
        if len({r['trace'] for r in rows if r['scene']==seed})!=1:
            raise ValueError('Physical trace differs between methods')
    for name,records in [('scenarios',rows),('verification',[dict(scene=r['scene'],**c) for r,cs in results for c in cs])]:
        with (DEST/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
