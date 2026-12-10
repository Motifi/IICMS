"""Frozen within-window integration sensitivity for the paper mobile radio."""
import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for var in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from envs.physical_downlink import downlink_links
from envs.paper_downlink import feasible_rates,paper_beams
from scripts.nc_switch_data import menu,CONFIG

OUT=ROOT/'analysis_outputs/nc_switch/window'
SEEDS=range(525100,525112)
SPEEDS=(15,30)
METHODS=('NC','CB_L5','strong3_CB_L2')
CONDITIONS={'development':(150.,300.,.1,.5),'paper':(50.,200.,2.,20.)}
FIELDS=('sum_mbps','air_sum_mbps','min_margin_mbps','feasible','air_failed','projection_only','micro_throttle_fraction')
BLOCKS=(1,8)


def bridge_prob(a,b,states,hold,remaining):
    """Conditional finite Markov transition given the endpoint after remaining further steps."""
    z=np.arange(states)
    next_prob=(1-hold)/states+hold*(a[...,None]==z)
    persist=hold**remaining
    end_prob=(1-persist)/states+persist*(z==b[...,None])
    w=next_prob*end_prob
    return w/w.sum(axis=-1,keepdims=True)


def integrate(radio,schedule,pairs):
    bank=[]
    throttled=[]
    for estimate,actual in pairs:
        w=paper_beams(estimate,schedule,radio.power,radio.noise)
        signal,interference,sinr,leak=downlink_links(actual,w,radio.noise,'power')
        air=radio.bandwidth*np.log2(1+sinr)
        rate,offered,af,uf=feasible_rates(air,schedule.serving,radio.capacity,radio.params.paper_xi)
        carried=rate@schedule.serving;power=(abs(w)**2).sum(axis=(0,2))
        if np.any(carried>radio.capacity/radio.params.paper_xi+1e-2) or np.any(power>radio.power*(1+1e-10)):
            raise ValueError('Microblock resource violation')
        throttled.append(bool((air-rate>1e-2).any()))
        bank.append((signal,interference,sinr,leak,air,rate,offered,af,uf,carried,power))
    return [np.mean(items,axis=0) for items in zip(*bank)],np.mean(throttled)


class Window:
    def __init__(self,radio,k,seed):
        self.radio=radio
        self.k=k
        self.native_pair=radio.channel_pair
        self.subrng=np.random.default_rng(np.random.SeedSequence([seed,202612,8]))
        self.native_hash=hashlib.sha256()
        self.micro_hash=hashlib.sha256()

    def pairs(self,start,end):
        r=self.radio;k=self.k
        old=r.state.copy()
        est,act=self.native_pair(start,end)
        self.native_hash.update(est.tobytes());self.native_hash.update(act.tobytes())
        if k==1:
            self.micro_hash.update(est.tobytes());self.micro_hash.update(act.tobytes())
            yield est,act
            return
        final=r.state
        states=r.params.paper_states
        hold=r.params.paper_markov_keep**(1/k)
        z=old
        beta=end/start
        native_tx=start*beta**(r.age_s[:,None]/r.step_s)
        norm_actual=act/np.sqrt(native_tx[...,None])
        for j in range(k):
            fraction=j/k
            strength=start*beta**fraction
            txstrength=start*beta**(fraction+r.age_s[:,None]/r.step_s)
            if j<k-1:
                prob=bridge_prob(z,final,states,hold,k-1-j)
                uniform=self.subrng.random(z.shape)
                z=(prob.cumsum(-1)<uniform[...,None]).sum(-1).clip(max=states-1)
                g=r.codebook[r.rows,r.cols,z]
                innovation=(self.subrng.normal(size=g.shape)+1j*self.subrng.normal(size=g.shape))/np.sqrt(2)
                rho=r.rho[:,None,None]
                tx=rho*g+np.sqrt(np.maximum(1-rho**2,0))*innovation
            else:
                g=r.codebook[r.rows,r.cols,final]
                tx=norm_actual
            a=np.sqrt(strength[...,None])*g
            b=np.sqrt(txstrength[...,None])*tx
            self.micro_hash.update(a.tobytes());self.micro_hash.update(b.tobytes())
            yield a,b

    def advance(self,schedule,start,end):
        values,self.throttled=integrate(self.radio,schedule,self.pairs(start,end))
        return self.radio._settle(schedule,*values)


def setup(seed,v,cond):
    env=IICMSMobileDiscreteActionEnv()
    lo,hi,ql,qh=CONDITIONS[cond]
    settings=json.loads(CONFIG.read_text())['environment']
    env.configure(argparse.Namespace(**(settings|dict(seed=seed,ue_speed=v,num_aps=30,num_agents=30,
        backhaul_lo=lo*1e6,backhaul_hi=hi*1e6,rate_req_lo_mbps=ql,rate_req_hi_mbps=qh,paper_xi=1))))
    return env,env.reset().reshape(30,4,16)


def collect(task):
    seed,v,cond,m,k=task
    env,obs=setup(seed,v,cond);core=env.env;radio=core._radio
    window=Window(radio,k,seed)
    radio.advance=window.advance
    ref,ref_obs=setup(seed,v,cond) if k==1 else (None,None)
    req=core._rate_req_mbps;cap=core.backhaul_caps/1e6;eye=np.eye(9)
    trace=hashlib.sha256(core.aps_xy.tobytes()+core.users_xy.tobytes())
    rows=[];actions=[]
    for t in range(200):
        if m=='strong3_CB_L2':
            choices,names=menu(obs,req,cap,core.action_names);act=choices[names.index(m)]
        else:act=np.full(30,core.action_names.index(m))
        acts=eye[act]
        obs=env.step_compact(acts)[0].reshape(30,4,16)
        metrics=core._last_physical_metrics
        if ref is not None:
            ref_obs=ref.step_compact(acts)[0].reshape(30,4,16)
            np.testing.assert_array_equal(obs,ref_obs)
            for field in ('rate','rate_pre','effective_load','ap_power','sinr','served_by_ap'):
                np.testing.assert_array_equal(metrics[field],ref.env._last_physical_metrics[field])
        delivered=metrics['rate']/1e6;air=metrics['rate_pre']/1e6
        ok=np.all(delivered>=req);air_ok=np.all(air>=req)
        rows.append([delivered.sum(),air.sum(),(delivered-req).min(),ok,not air_ok,air_ok and not ok,window.throttled])
        actions.append(act);trace.update(core.users_xy.tobytes())
    env.close()
    if ref is not None:ref.close()
    np.savez_compressed(OUT/'raw'/f's{seed}_v{v}_{cond}_{m}_k{k}.npz',values=rows,fields=FIELDS,
        actions=np.asarray(actions,dtype=np.uint8),geometry=trace.hexdigest(),native=window.native_hash.hexdigest(),
        micro=window.micro_hash.hexdigest(),cap=cap,req=req)


def registration():
    return dict(scope='Exploratory sensitivity, independent development only; no training, no model selection.',
        seeds=list(SEEDS),speed=SPEEDS,conditions=CONDITIONS,methods=METHODS,K=BLOCKS,config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),slow_slots=200,slow_seconds=.5,
        shared='Native schedule-once API and 1 ms aging. Equal-time K-way partition, geometric-mean interpolation of large-scale gains between actual native position endpoints. Snapshot pilots at j/K of each slow slot, actual at pilot+1 ms.',
        bridge='Per-link keep/uniform reset chain T. T_sub hold=0.9^(1/8), T_sub^8=T. Exact Markov bridge samples 7 intermediate states conditional on original old/final native states. K=8 final subblock shares original final codebook index and normalized aged small-scale draw; its large-scale gain/time differs from K=1. Other subblock aging innovations independent conditional on pilot states, deterministic independent auxiliary RNG. No claim of 8 coherence blocks.',
        settlement='Per subblock re-solve transmit directions and allocate per-AP power and payload. Average delivered UE rates over all subblocks before checking QoS. Subsequent arrived reports are aggregated delivered UE rates and AP carried load.',
        validation='K=1 versus independent unmodified native step every slot. Compare geometry/native pair hashes across K, micro hashes within K across policies/endpoints. 95% paired bootstrap percentile intervals resampling 12 scenes, not time steps; 10000 resamples.')


def save_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def summarize(tasks):
    rows=[];slow={};fast={};quant={};groups={}
    for seed,v,c,m,k in tasks:
        with np.load(OUT/'raw'/f's{seed}_v{v}_{c}_{m}_k{k}.npz') as d:
            key=(seed,v);dig=(str(d['geometry']),str(d['native']))
            assert slow.setdefault(key,dig)==dig
            assert fast.setdefault((seed,v,k),str(d['micro']))==str(d['micro'])
            lo,hi,ql,qh=CONDITIONS[c];units=np.r_[(d['cap']-lo)/(hi-lo),(d['req']-ql)/(qh-ql)]
            np.testing.assert_allclose(quant.setdefault(seed,units),units,atol=1e-14,rtol=0)
            vals=d['values'];ok=vals[:,3].astype(bool)
            row=dict(seed=seed,speed=v,condition=c,method=m,K=k,full=int(ok.all()),
                     **dict(zip(FIELDS,vals.mean(0))))
            row['min_margin_mbps']=vals[:,2].min()
            rows.append(row);groups.setdefault((v,c,m,k),[]).append(row)
    save_csv(OUT/'scenarios.csv',rows)
    rng=np.random.default_rng(525099)
    ids=rng.integers(0,12,(10000,12))
    stats=[];contrast=[]
    for v in SPEEDS:
        for c in CONDITIONS:
            for m in METHODS:
                bands={}
                for k in BLOCKS:
                    cases=groups[(v,c,m,k)]
                    assert [r['seed'] for r in cases]==list(SEEDS)
                    bands[k]={n:np.array([r[n] for r in cases]) for n in ('full',*FIELDS)}
                    stats.append(dict(speed=v,condition=c,method=m,K=k,**{n:a.mean() for n,a in bands[k].items()}))
                for n in ['sum_mbps','feasible','full']:
                    delta=bands[8][n]-bands[1][n]
                    low,high=np.percentile(delta[ids].mean(1),[2.5,97.5])
                    contrast.append(dict(speed=v,condition=c,method=m,endpoint=n,k8_minus_k1=delta.mean(),low=low,high=high))
    save_csv(OUT/'summary.csv',stats);save_csv(OUT/'paired.csv',contrast)
    (OUT/'audit.json').write_text(json.dumps(dict(trajectories=len(rows),slow_pairs=len(slow),per_k_micro_pairs=len(fast),quantile_pairs=len(quant),
        exact_native_k1_traces=len(rows)//2,exact_native_k1_steps=200*len(rows)//2),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register',action='store_true');parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args();OUT.mkdir(exist_ok=True,parents=True)
    text=json.dumps(registration(),indent=2);reg=OUT/'registration.json'
    if args.register:
        if reg.exists() and reg.read_text()!=text:raise ValueError('Registration drift')
        reg.write_text(text);print('Registered before simulation');return
    if not reg.exists() or reg.read_text()!=text:raise ValueError('Protocol must be registered first')
    (OUT/'raw').mkdir(exist_ok=True)
    tasks=[(s,v,c,m,k) for s in SEEDS for v in SPEEDS for c in CONDITIONS for m in METHODS for k in BLOCKS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,_ in enumerate(pool.map(collect,tasks),1):
            if i%24==0:print(i,'/',len(tasks),flush=True)
    summarize(tasks)
if __name__=='__main__':main()
