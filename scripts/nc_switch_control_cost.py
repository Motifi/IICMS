"""Closed-loop cost of receiver protection requests under one shared per-AP bit budget."""
import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from envs.paper_downlink import feasible_rates
from envs.physical_downlink import downlink_links
from scripts import nc_switch_requests as base

OUT=base.OUT/'control_cost'
METHODS=('NC','strong1_CB_L2','strong1_CB_L5','strong3_CB_L2')
# Bytes per explicit protected UE -> AP relation in one 0.5 s decision.
PROFILES={'free':(0,0),'short':(32,16),'refresh':(65536,16384),'stress':(524288,131072)}
SEEDS=range(base.PLAN['scenarios'][0],base.PLAN['scenarios'][1]+1)
FIELDS=('sum_mbps','min_margin_mbps','air_mbps','dl_mbps','ul_mbps','max_ap_control_fraction',
        'direct_payload_loss_mbps','max_total_excess_mbps','any_payload_throttle','requests')


def charge(air,serving,protect,capacity,xi,seconds,profile):
    count=np.asarray(protect).sum(axis=0)
    dl=count*profile[0]*8/seconds;ul=count*profile[1]*8/seconds
    budget=np.asarray(capacity)/xi
    remaining=budget-dl-ul
    if np.any(remaining<0):
        raise ValueError('Control alone exceeds the physical budget; request admission would be required')
    rates,offered,ap_scale,ue_scale=feasible_rates(air,serving,remaining,1.)
    carried=rates@serving;excess=carried+dl+ul-budget
    if np.max(excess)>1e-5:raise ValueError('Payload and control exceed shared AP budget')
    return rates,offered,ap_scale,ue_scale,carried,dl,ul,excess


class ControlLayer:
    def __init__(self,radio,profile):
        self.r=radio;self.profile=profile;self.trace=hashlib.sha256()

    def advance(self,schedule,beta0,beta1):
        r=self.r
        h,g=r.channel_pair(beta0,beta1)
        self.trace.update(h.tobytes());self.trace.update(g.tobytes())
        w,_=base.requested_beams(h,schedule,r.power,r.noise)
        sig,inter,sinr,leak=downlink_links(g,w,r.noise,'power')
        air=r.bandwidth*np.log2(1+sinr)
        rates,off,aps,ues,carried,dl,ul,excess=charge(air,schedule.serving,schedule.protect,r.capacity,
                    r.params.paper_xi,r.step_s,self.profile)
        same_action_free=feasible_rates(air,schedule.serving,r.capacity,r.params.paper_xi)[0]
        power=(abs(w)**2).sum((0,2))
        if (power>r.power+1e-10).any():raise ValueError('Transmit power violation')
        self.extra=(dl.sum()/1e6,ul.sum()/1e6,np.max((dl+ul)/(r.capacity/r.params.paper_xi)),
                    (same_action_free-rates).sum()/1e6,excess.max()/1e6,int((aps<1-1e-12).any()),int(schedule.protect.sum()))
        metrics=r._settle(schedule,sig,inter,sinr,leak,air,rates,off,aps,ues,carried,power)
        metrics['overloaded']=off+dl+ul>r.capacity/r.params.paper_xi
        metrics['fronthaul_dl_control_bits']=dl*r.step_s
        metrics['fronthaul_ul_control_bits']=ul*r.step_s
        return metrics


def replay(task):
    seed,name,cost,bytes_dl,bytes_ul=task
    env,obs=base.make_env(seed);core=env.env
    req=core._rate_req_mbps;cap=core.backhaul_caps/1e6
    trace=hashlib.sha256(core.aps_xy.tobytes()+req.tobytes()+cap.tobytes())
    hook=ControlLayer(core._radio,(bytes_dl,bytes_ul));core._radio.advance=hook.advance
    rows=[];actions=[]
    for _ in range(base.PLAN['horizon']):
        plans,labels=base.menu(obs,req,cap,core.action_names)
        act=plans[labels.index(name)]
        obs,s=base.step(env,act)
        trace.update(core.users_xy.tobytes())
        rows.append((s.sum_mbps,s.margin_mbps,s.air_mbps,*hook.extra));actions.append(act)
    env.close()
    return (seed,name,cost,np.array(rows),np.array(actions,dtype=np.uint8),trace.hexdigest(),hook.trace.hexdigest())


def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--stress-dl-bytes',type=int,default=PROFILES['stress'][0])
    p.add_argument('--stress-ul-bytes',type=int,default=PROFILES['stress'][1])
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--register',action='store_true')
    a=p.parse_args()
    if min(a.stress_dl_bytes,a.stress_ul_bytes)<0:raise ValueError('Negative control size')
    profiles=PROFILES|{'stress':(a.stress_dl_bytes,a.stress_ul_bytes)}
    dest=a.output.resolve();dest.mkdir(parents=True,exist_ok=True);reg=dest/'registration.json'
    content=dict(seeds=list(SEEDS),methods=METHODS,profiles_dl_ul_bytes=profiles,
        sources={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                 [Path(__file__),Path(base.__file__),base.REG,base.CONFIG,base.DEST/'scenarios.csv']},
        accounting='Per protected UE and requested AP per 0.5s. Controller -> AP DL and AP -> controller UL share the per-AP budget C/xi with payload. UE action already available centrally. No additional serving-AP hop, no radio UL signaling, no extra deadline or loss assumed. Requests charged even for idle target AP. The received report is the post-charge UE rate and actual carried UE load.',
        size_basis='Short lower-cost illustration: 32-byte directive, 16-byte reply. Refresh and stress represent hypothetical batched messages: 64/16 KiB and 512/128 KiB per relationship per decision. These are sensitivity levels, not paper-specified overhead.',
        endpoints='200-step full trajectories, all-UE passing slots, unconditional delivered sum Mbps; lost/rescued versus free identical policy and fixed NC; 95% paired scenario-bootstrap intervals. No model selection.')
    if a.register:
        if reg.exists() and json.loads(reg.read_text())!=json.loads(json.dumps(content)):raise ValueError('Different registration')
        reg.write_text(json.dumps(content,indent=2));return
    if not reg.exists() or json.loads(reg.read_text())!=json.loads(json.dumps(content)):raise ValueError('Run --register with identical source and configuration')
    with (base.DEST/'scenarios.csv').open() as f:
        original={(int(r['scene']),r['policy']):r for r in csv.DictReader(f) if r['mode']=='honor_receiver_requests'}
    raw=dest/'raw';raw.mkdir(exist_ok=True)
    tasks=[(s,m,c,*sz) for s in SEEDS for m in METHODS for c,sz in profiles.items()]
    traces={}; bank={};scenes=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for seed,m,c,v,act,geo,h in pool.map(replay,tasks):
            if traces.setdefault(seed,(geo,h))!=(geo,h):raise AssertionError('Unpaired policy traces')
            r=original[seed,m]
            assert geo==r['trace'] and h==r['channel_sha']
            if c=='free':
                np.testing.assert_allclose(v[:,0].mean(),float(r['sum_mbps']),rtol=1e-13)
                assert (v[:,1]>=0).sum()==int(r['passing_slots']) and (v[:,1]>=0).all()==bool(int(r['full']))
            np.savez_compressed(raw/f'{seed}_{m}_{c}.npz',values=v,fields=FIELDS,actions=act,channel=h,geometry=geo)
            bank[seed,m,c]=(v,act)
    idx=np.random.default_rng(528921).integers(0,len(SEEDS),(10000,len(SEEDS)))
    summary=[]
    for c in profiles:
        for m in METHODS:
            ss=[]
            for seed in SEEDS:
                v,act=bank[seed,m,c];f,fa=bank[seed,m,'free'];nc,_=bank[seed,'NC','free']
                ok=v[:,1]>=0;fo=f[:,1]>=0;no=nc[:,1]>=0
                row=dict(seed=seed,method=m,cost=c,sum_mbps=v[:,0].mean(),feasible_slots=int(ok.sum()),full=int(ok.all()),
                    lost_vs_free=int((~ok&fo).sum()),rescue_vs_free=int((ok&~fo).sum()),
                    lost_vs_nc=int((~ok&no).sum()),rescue_vs_nc=int((ok&~no).sum()),
                    delta_mbps_vs_free=(v[:,0]-f[:,0]).mean(),delta_mbps_vs_nc=(v[:,0]-nc[:,0]).mean(),
                    changed_actions_steps=int(np.any(act!=fa,axis=1).sum()),mean_dl_mbps=v[:,3].mean(),mean_ul_mbps=v[:,4].mean(),
                    max_ap_control_fraction=v[:,5].max(),mean_direct_cost_mbps=v[:,6].mean(),max_total_excess_mbps=v[:,7].max())
                scenes.append(row);ss.append(row)
            out=dict(method=m,cost=c)
            for key in ss[0]:
                if key in ('method','cost','seed'):continue
                vals=np.array([r[key] for r in ss])
                if key in ('full','feasible_slots','lost_vs_free','rescue_vs_free','lost_vs_nc','rescue_vs_nc','changed_actions_steps'):
                    out[key]=int(vals.sum())
                elif key.startswith('max_'):out[key]=vals.max()
                else:out[key]=vals.mean()
                if key.startswith('delta_mbps'):
                    out[key+'_lo'],out[key+'_hi']=np.percentile(vals[idx].mean(1),[2.5,97.5])
            summary.append(out)
    write(dest/'scenarios.csv',scenes);write(dest/'summary.csv',summary)
    contrasts=[]
    for c in profiles:
        pairs=[(bank[s,'strong1_CB_L5',c][0],bank[s,'strong1_CB_L2',c][0]) for s in SEEDS]
        delta=np.array([(x[:,0]-y[:,0]).mean() for x,y in pairs])
        low,high=np.percentile(delta[idx].mean(1),[2.5,97.5])
        contrasts.append(dict(cost=c,L5_minus_L2_mbps=delta.mean(),lo=low,hi=high,
            lost_L5_vs_L2=sum(((x[:,1]<0)&(y[:,1]>=0)).sum() for x,y in pairs),
            rescued_L5_vs_L2=sum(((x[:,1]>=0)&(y[:,1]<0)).sum() for x,y in pairs)))
    write(dest/'length_contrasts.csv',contrasts)
    print('Verified 320 trajectories including 80 original zero-cost checks',flush=True)
if __name__=='__main__':main()
