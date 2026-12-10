"""Exact, CSI-independent one-slot equivalence of candidate schedules in the paper kernel."""
import argparse
import csv
import json
import os
import sys
from itertools import product
from pathlib import Path
from time import perf_counter
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from envs.physical_downlink import Schedule,downlink_links
from envs.paper_downlink import paper_beams,feasible_rates
from scripts.nc_switch_data import CONFIG,menu

OUT=ROOT/'analysis_outputs/nc_switch/equivalence'
STEPS=(4,104)
NAMED=('NC','CB_L2','CB_L3','CB_L4','CB_L5','JT_L2','JT_L3','JT_L4','JT_L5')


def signature(schedule):
    """Exact conditional equivalence certificate. UE and AP labels remain ordered."""
    serving=schedule.serving
    neighbors=serving @ (serving|schedule.protect).T
    np.fill_diagonal(neighbors,False)
    neighbors[schedule.mode==2]=False
    return serving.shape,np.packbits(serving).tobytes(),np.packbits(neighbors).tobytes()


def build_schedules(order,joints,names,n_ap):
    """Top-L is frozen from the arrived report before the trial channel is drawn."""
    modes=np.array([2 if name=='NC' else int(name.startswith('CB')) for name in names])
    sizes=np.array([1 if name=='NC' else int(name.split('_L')[1]) for name in names])
    return [Schedule.from_clusters(modes[a],[order[k,:l] for k,l in enumerate(sizes[a])],n_ap) for a in joints]


def score(schedule,estimate,actual,radio):
    w=paper_beams(estimate,schedule,radio.power,radio.noise)
    u=radio.bandwidth*np.log2(1+downlink_links(actual,w,radio.noise,'power')[2])/1e6
    rates=feasible_rates(u,schedule.serving,radio.capacity/1e6,radio.params.paper_xi)[0]
    power=(abs(w)**2).sum(axis=(0,2))
    return u,rates,power


def evaluate(joints,order,names,radio,h,g,cache=True):
    """No persistent cache: the dictionary belongs to this one frozen radio realization."""
    schedules=build_schedules(order,joints,names,len(radio.capacity))
    values=[];saved={}
    for sch in schedules:
        if cache:
            key=signature(sch)
            if key not in saved:saved[key]=score(sch,h,g,radio)
            values.append(saved[key])
        else:values.append(score(sch,h,g,radio))
    return tuple(map(np.stack,zip(*values))),len(saved) if cache else len(values)


def pair_choice(order,ratio,rng):
    # Prefer pairs whose mutual inclusion of the OTHER primary changes from L2 to L5.
    a=np.arange(len(order))
    cross=(order[:,None,:]==order[None,:,0,None])
    low=cross[:,:,:2].any(-1);high=cross.any(-1)
    pairs=np.argwhere(np.triu(high & high.T & (~low | ~low.T) &
                              (order[:,None,0]!=order[None,:,0]),1))
    if not len(pairs):
        pairs=np.stack(np.triu_indices(len(a),1),axis=-1)
    # In half the cases prioritize an at-risk UE to expose any QoS effects.
    if rng.random()<.5:
        return pairs[np.argmin(ratio[pairs].min(axis=1))]
    return pairs[rng.integers(len(pairs))]


def candidate_sets(core,obs,rng):
    order=core._candidate_ap_order()
    req=core._rate_req_mbps
    names=core.action_names
    choices,_=menu(obs,req,core.backhaul_caps/1e6,names)
    nc=names.index('NC')
    focal=rng.integers(30)
    single=np.full((9,30),nc);single[:,focal]=np.arange(9)
    u,v=pair_choice(order,obs[:,-1,0]*100/req,rng)
    pair=np.full((81,30),nc)
    pair[:,[u,v]]=np.array(list(product(range(9),repeat=2)))
    random_joint=rng.integers(0,9,size=(9,30))
    sets=dict(single9=single,pair81=pair,menu12=choices,random9=random_joint)
    strong=choices[4]!=nc
    for row,k in zip(range(1,5),(1,3,6,12)):
        edited=choices[row]!=nc
        proposals=np.full((4,30),nc)
        for j,l in enumerate((2,3,4,5)):proposals[j,edited]=names.index(f'CB_L{l}')
        sets[f'CB_{k}edits_L2to5']=proposals
    return sets,order,(u,v)


def checked(a,b):
    for x,y in zip(a,b):np.testing.assert_allclose(x,y,rtol=1e-11,atol=1e-10)
    return np.max(abs(a[1]-b[1]))


def scene(seed):
    if seed not in (*range(521000,521048),*range(522000,522016)):raise ValueError('Unregistered scene')
    settings=json.loads(CONFIG.read_text())['environment']
    env=IICMSMobileDiscreteActionEnv()
    env.configure(argparse.Namespace(**(settings|dict(seed=int(seed),ue_speed=15,num_aps=30,num_agents=30))))
    obs=env.reset().reshape(30,4,16);core=env.env
    names=core.action_names;req=core._rate_req_mbps
    nc=names.index('NC');l2=names.index('CB_L2');l5=names.index('CB_L5')
    radio=core._radio
    draw=radio.channel_pair
    def capture(*args):
        capture.pair=draw(*args)
        return capture.pair
    radio.channel_pair=capture
    rng=np.random.default_rng(seed+7483);measures=[];effects=[]
    for t in range(STEPS[-1]+1):
        if t in STEPS:sets,order,(u,v)=candidate_sets(core,obs,rng)
        obs=env.step_compact(np.eye(9)[np.full(30,nc)])[0].reshape(30,4,16)
        if t not in STEPS:continue
        h,g=capture.pair
        for label,actions in sets.items():
            # CPU times include schedule construction, signature/hash and gather; alternate order.
            results={};times={}
            for cached in ([True,False] if (seed+t)%3==0 else [False,True]):
                start=perf_counter()
                results[cached],count=evaluate(actions,order,names,radio,h,g,cached)
                times[cached]=perf_counter()-start
                if cached:unique=count
            err=checked(results[False],results[True])
            direct=results[False][1]
            certified=results[True][1]
            np.testing.assert_array_equal((direct>=req).all(1),(certified>=req).all(1))
            measures.append(dict(seed=seed,step=t,candidates=label,n=len(actions),unique=unique,
                                 direct_ms=1000*times[False],cached_ms=1000*times[True],max_abs_rate_error=err))
            if label in ('single9','pair81'):
                i,j=(l2,l5) if label=='single9' else (9*l2+l2,9*l5+l5)
                weak1=(direct[i]-req).min();weak2=(direct[j]-req).min()
                sch=build_schedules(order,actions[[i,j]],names,core.ap_num)
                effects.append(dict(seed=seed,step=t,intervention=label,eq_signature=int(signature(sch[0])==signature(sch[1])),
                    same_weak_qos=int((weak1>=0)==(weak2>=0)),qos_difference=int(weak2>=0)-int(weak1>=0),
                    delta_sr=direct[j].sum()-direct[i].sum(),delta_margin=weak2-weak1,
                    max_abs_ue_delta=np.max(abs(direct[i]-direct[j])),
                    mutual_top5=int(order[u,0] in order[v,:5] and order[v,0] in order[u,:5]),
                    mutual_top2=int(order[u,0] in order[v,:2] and order[v,0] in order[u,:2])))
    env.close()
    return measures,effects


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    rng=np.random.default_rng(11317)
    seeds=np.r_[rng.choice(np.arange(521000,521048),8,replace=False),rng.choice(np.arange(522000,522016),8,replace=False)]
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'protocol.json').write_text(json.dumps(dict(seeds=seeds.tolist(),steps=STEPS,
         speed=15,pair_selection='Distinct primaries with mutual L5 but not mutual L2 if available; equal chance random pair or pair containing weakest prior UE; targeted mechanism diagnosis.',
         timing='Serial CPU, one BLAS thread; both timed paths build schedules from reported ranked APs, direct vs signature dictionary + original radio kernel; balanced deterministic order.'),indent=2))
    allrows=[];effects=[]
    for seed in seeds:
        r,e=scene(int(seed));allrows.extend(r);effects.extend(e)
    write(OUT/'schedules.csv',allrows);write(OUT/'interventions.csv',effects)
    summary=[]
    for name in dict.fromkeys(r['candidates'] for r in allrows):
        rows=[r for r in allrows if r['candidates']==name]
        vals=lambda k:np.array([r[k] for r in rows])
        summary.append(dict(candidates=name,raw_count=rows[0]['n'],unique_min=int(vals('unique').min()),
            unique_mean=vals('unique').mean(),unique_max=int(vals('unique').max()),
            direct_ms=vals('direct_ms').mean(),cached_ms=vals('cached_ms').mean(),
            paired_speedup_median=np.median(vals('direct_ms')/vals('cached_ms')),
            aggregate_speedup=vals('direct_ms').sum()/vals('cached_ms').sum(),
            max_error_mbps=vals('max_abs_rate_error').max()))
    write(OUT/'summary.csv',summary)
    print(summary)
if __name__=='__main__':main()
