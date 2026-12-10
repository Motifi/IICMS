"""Test whether NC transmitters listening to neighboring CB requests changes the value of L."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from envs.paper_downlink import paper_beams, feasible_rates
from envs.physical_downlink import Schedule, downlink_links, unit_vector
from scripts.eval_nc_switch import make_env, step
from scripts.nc_switch_data import menu, OUT, CONFIG

REG=ROOT/'configs/nc_switch_requests.json'
PLAN=json.loads(REG.read_text())
DEST=OUT/'requests'


def requested_beams(h,schedule,power,noise):
    beams=paper_beams(h,schedule,power,noise)
    served=schedule.serving
    shares=power/served.sum(axis=0).clip(min=1)
    updates=0
    for ap in np.flatnonzero(schedule.protect.any(axis=0)):
        tx=np.flatnonzero(served[:,ap] & (schedule.mode==2))
        if not len(tx):
            continue
        victims=schedule.protect[:,ap]
        # At this AP the NC transmitters are serving UEs, disjoint from protected receivers.
        leakage=h[victims,ap]
        gram=leakage.T@leakage.conj()
        gram.flat[::gram.shape[0]+1]+=noise
        direction=np.linalg.solve(gram,h[tx,ap].T).T
        norms=np.linalg.norm(direction,axis=1,keepdims=True)
        beams[tx,ap]=np.divide(direction,norms,out=np.zeros_like(direction),where=norms>0)*np.sqrt(shares[ap])
        updates+=len(tx)
    return beams,updates


def physical(radio,schedule,estimate,actual,listen):
    if listen:
        w,updates=requested_beams(estimate,schedule,radio.power,radio.noise)
    else:
        w,updates=paper_beams(estimate,schedule,radio.power,radio.noise),0
    desired,interference,sinr,leakage=downlink_links(actual,w,radio.noise,'power')
    air=radio.bandwidth*np.log2(1+sinr)
    rates,offered,ap_scale,ue_scale=feasible_rates(air,schedule.serving,radio.capacity,radio.params.paper_xi)
    carried=rates@schedule.serving
    power=(abs(w)**2).sum(axis=(0,2))
    if (power>radio.power+1e-10).any() or (carried>radio.capacity/radio.params.paper_xi+1e-5).any():
        raise ValueError('Post-settlement power or payload capacity exceeded')
    return (desired,interference,sinr,leakage,air,rates,offered,ap_scale,ue_scale,carried,power),updates


class FastLayer:
    def __init__(self,radio,listen):
        self.radio=radio
        self.listen=listen
        self.trace=hashlib.sha256()
        self.channel_pair=None
        self.updates=0
        self.requests=0

    def advance(self,schedule,beta_start,beta_end):
        self.channel_pair=self.radio.channel_pair(beta_start,beta_end)
        for h in self.channel_pair:
            self.trace.update(h.tobytes())
        metrics,updates=physical(self.radio,schedule,*self.channel_pair,self.listen)
        self.updates+=updates
        self.requests+=int(schedule.protect.sum())
        return self.radio._settle(schedule,*metrics)


def run(task):
    seed,mode,policy=task
    env,obs=make_env(seed)
    core=env.env
    req,cap=core._rate_req_mbps,core.backhaul_caps/1e6
    hook=FastLayer(core._radio,mode=='honor_receiver_requests')
    core._radio.advance=hook.advance
    nc=core.action_names.index('NC')
    trace=hashlib.sha256(core.aps_xy.tobytes()+req.tobytes()+cap.tobytes())
    slots=[]
    contrast=[]
    try:
        for t in range(PLAN['horizon']):
            profiles,labels=menu(obs,req,cap,core.action_names)
            weak=np.argsort(obs[:,-1,0]*100/req,kind='stable')
            if policy in labels:
                act=profiles[labels.index(policy)]
            elif policy.startswith('weak'):
                act=np.full(len(req),nc)
                k=3 if policy.startswith('weak3_') else 1
                act[weak[:k]]=core.action_names.index(policy.split('_',1)[1])
            else:
                act=np.full(len(req),core.action_names.index(policy))
            candidates=[]
            if policy=='NC' and t%10==4:
                for l in ('CB_L2','CB_L5'):
                    alternative=act.copy()
                    alternative[weak[0]]=core.action_names.index(l)
                    modes=np.array([core.joint_actions[i][0] for i in alternative])
                    candidates.append(Schedule.from_clusters(modes,core._clusters_for_actions(alternative),core.ap_num))
            obs,s=step(env,act)
            trace.update(core.users_xy.tobytes())
            slots.append((s.sum_mbps,s.margin_mbps,s.throttle_mbps))
            if candidates:
                r=[physical(core._radio,sch,*hook.channel_pair,hook.listen)[0][5]/1e6 for sch in candidates]
                contrast.append(dict(scene=seed,step=t,mode=mode,delta_mbps=float((r[1]-r[0]).sum()),
                          max_change_mbps=float(abs(r[1]-r[0]).max()),l2_ok=int((r[0]>=req).all()),
                          l5_ok=int((r[1]>=req).all())))
    finally:
        env.close()
    a=np.array(slots)
    return dict(scene=seed,mode=mode,policy=policy,sum_mbps=a[:,0].mean(),passing_slots=int((a[:,1]>=0).sum()),
                full=int((a[:,1]>=0).all()),mean_throttled_mbps=a[:,2].mean(),beam_updates=hook.updates,
                requested_links=hook.requests,trace=trace.hexdigest(),channel_sha=hook.trace.hexdigest()),contrast


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=4)
    opts=p.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    sources=[REG,CONFIG,Path(__file__),ROOT/'scripts/nc_switch_data.py',ROOT/'envs/paper_downlink.py']
    registration={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    path=DEST/'registration.json'
    if path.exists() and json.loads(path.read_text())!=registration:
        raise ValueError('Inconsistent mixed-mode study revision')
    path.write_text(json.dumps(registration,indent=2))
    seeds=range(PLAN['scenarios'][0],PLAN['scenarios'][1]+1)
    tasks=[(s,m,p) for s in seeds for m in PLAN['modes'] for p in PLAN['policies']]
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        results=list(pool.map(run,tasks))
    rows=[r for r,_ in results]
    for s in seeds:
        if len({(r['trace'],r['channel_sha']) for r in rows if r['scene']==s})!=1:
            raise ValueError('Unpaired channel or trajectory')
    for name,data in [('scenarios',rows),('one_user',[v for _,vs in results for v in vs])]:
        with (DEST/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
