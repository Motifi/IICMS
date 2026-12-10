"""Preregistered 2 x 2 capacity/QoS sensitivity with causal 100-second rollouts."""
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
from scripts.nc_switch_data import CONFIG,menu

OUT=ROOT/'analysis_outputs/nc_switch/sensitivity'
SEEDS=range(525000,525012)
SPEEDS=(15,30)
CAPS={'dev':(150.,300.),'paper':(50.,200.)}
QOS={'dev':(.1,.5),'paper':(2.,20.)}
METHODS=('NC','CB_L5','JT_L2','strong3_CB_L2')
FIELDS=('sum_mbps','air_sum_mbps','pass_all','air_fail','projection_only','limited_slot',
        'limited_ap_fraction','limited_ue_fraction','cap_floor_impossible','power_floor_impossible','max_ap_excess_mbps')


def diagnostics(air,rate,mask,cap,req,h2,noise,power,bandwidth):
    """No-interference optimistic minimum transmit power needed at each serving AP."""
    budget_signal=noise*np.expm1(np.log(2)*req*1e6/bandwidth)
    gain=np.where(mask,h2,0.)
    max_signal=power*gain.sum(axis=1)
    residual=np.maximum(0.,budget_signal[:,None]-(max_signal[:,None]-power*gain))
    min_power=np.divide(residual,gain,out=np.zeros_like(gain),where=gain>0)
    power_impossible=np.any(max_signal<budget_signal) or np.any(min_power.sum(axis=0)>power*(1+1e-12))
    offered=air@mask
    carried=rate@mask
    cf=req@mask
    air_ok=(air>=req).all()
    ok=(rate>=req).all()
    excess=(carried-cap).max()
    if excess>1e-8 or np.any(rate>air+1e-8):
        raise AssertionError('Invalid physical settlement')
    return (rate.sum(),air.sum(),ok,not air_ok,air_ok and not ok,(offered>cap+1e-8).any(),
            (offered>cap+1e-8).mean(),(air-rate>1e-8).mean(),(cf>cap+1e-8).any(),power_impossible,excess)


def registration():
    return dict(scope='independent development sensitivity, no training or selection',seeds=list(SEEDS),
        speeds=SPEEDS,capacities_mbps=CAPS,qos_mbps=QOS,methods=METHODS,num_aps=30,num_ues=30,
        steps=200,slot_seconds=.5,xi=1,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        strong3_input='Actual previously arrived rates/loads in this run, current contracts.',
        pairing='All 16 cells per speed and seed must have identical per-step positions, estimated and actual complex channels. Initial AP/UE layout and uniform cap/QoS quantiles also match across speeds.',
        metrics=FIELDS,power_bound='For each UE relax all interference, assume ideal MRT and full power at other serving APs. Sum remaining mandatory power by AP. Violations are necessary infeasibility certificates for the active schedule only.')


def collect(task):
    seed,v,ck,qk,method=task
    path=OUT/'raw'/f's{seed}_v{v}_{ck}_{qk}_{method}.npz'
    env=IICMSMobileDiscreteActionEnv()
    cmin,cmax=CAPS[ck];qmin,qmax=QOS[qk]
    settings=json.loads(CONFIG.read_text())['environment']
    env.configure(argparse.Namespace(**(settings|dict(seed=seed,ue_speed=v,num_aps=30,num_agents=30,paper_xi=1,
        backhaul_lo=cmin*1e6,backhaul_hi=cmax*1e6,rate_req_lo_mbps=qmin,rate_req_hi_mbps=qmax))))
    obs=env.reset().reshape(30,4,16);core=env.env;radio=core._radio
    cap=core.backhaul_caps/1e6;req=core._rate_req_mbps
    layout=hashlib.sha256(core.aps_xy.tobytes()+core.users_xy.tobytes()).hexdigest()
    geo=hashlib.sha256();channel=hashlib.sha256()
    original=radio.channel_pair
    def capture(*args):
        estimate,actual=original(*args)
        channel.update(estimate.tobytes());channel.update(actual.tobytes())
        capture.gain=(abs(actual)**2).sum(axis=-1)
        return estimate,actual
    radio.channel_pair=capture
    names=core.action_names;eye=np.eye(9)
    rows=[];actions=[]
    for t in range(200):
        if method=='strong3_CB_L2':
            choices,labels=menu(obs,req,cap,names)
            act=choices[labels.index(method)]
        else:
            act=np.full(30,names.index(method))
        actions.append(act)
        obs=env.step_compact(eye[act])[0].reshape(30,4,16)
        m=core._last_physical_metrics
        rows.append(diagnostics(m['rate_pre']/1e6,m['rate']/1e6,m['served_by_ap'],cap,req,
                    capture.gain,radio.noise,radio.power,radio.bandwidth))
        geo.update(core.users_xy.tobytes())
    env.close()
    np.savez_compressed(path,values=rows,fields=FIELDS,actions=np.array(actions,dtype=np.uint8),cap=cap,req=req,
                        layout=layout,geometry=geo.hexdigest(),channel=channel.hexdigest())


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def summarize(tasks):
    scenarios=[];geo={};layout={};quantiles={};action_bank={}
    for seed,v,c,q,method in tasks:
        path=OUT/'raw'/f's{seed}_v{v}_{c}_{q}_{method}.npz'
        with np.load(path) as d:
            sig=(str(d['geometry']),str(d['channel']))
            assert geo.setdefault((seed,v),sig)==sig
            assert layout.setdefault(seed,str(d['layout']))==str(d['layout'])
            lo,hi=CAPS[c];low,high=QOS[q]
            u=np.r_[(d['cap']-lo)/(hi-lo),(d['req']-low)/(high-low)]
            np.testing.assert_allclose(quantiles.setdefault(seed,u),u,atol=1e-14,rtol=0)
            if method=='strong3_CB_L2':action_bank[(seed,v,c,q)]=d['actions']
            data=d['values'];metrics=dict(zip(FIELDS,data.T))
            np.testing.assert_array_equal(metrics['pass_all']+metrics['air_fail']+metrics['projection_only'],np.ones(200))
            scenarios.append(dict(seed=seed,speed=v,cap=c,qos=q,method=method,full=int(metrics['pass_all'].all()),
                **{k:float(a.max() if k=='max_ap_excess_mbps' else a.mean()) for k,a in metrics.items()}))
    write_csv(OUT/'scenarios.csv',scenarios)
    summary=[]
    for v in SPEEDS:
        for c in CAPS:
            for q in QOS:
                for m in METHODS:
                    rows=[r for r in scenarios if (r['speed'],r['cap'],r['qos'],r['method'])==(v,c,q,m)]
                    assert len(rows)==12
                    summary.append(dict(speed=v,cap=c,qos=q,method=m,scenes=len(rows),full=sum(r['full'] for r in rows),
                        **{k:(max(r[k] for r in rows) if k=='max_ap_excess_mbps' else np.mean([r[k] for r in rows])) for k in FIELDS}))
    write_csv(OUT/'summary.csv',summary)
    changes={f'v{v}_{c}':sum((action_bank[(seed,v,c,'dev')]!=action_bank[(seed,v,c,'paper')]).any(axis=1).sum()
                 for seed in SEEDS).item() for v in SPEEDS for c in CAPS}
    audit=dict(verified_speed_scenario_pairs=len(geo),trajectories=len(scenarios),slots=200*len(scenarios),
               max_quantile_tolerance=1e-14,geometry_and_channel_sha256_identical_within_each_pair=True,
               distinct_speed_independent_initial_layouts=len(layout),strong3_changed_steps_when_only_q_changed=changes)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--register',action='store_true')
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    text=json.dumps(registration(),indent=2)
    path=OUT/'registration.json'
    if a.register:
        if path.exists() and path.read_text()!=text:
            raise ValueError('Different prior registration exists')
        path.write_text(text);print('Registered before replay',flush=True);return
    if not path.exists() or path.read_text()!=text:
        raise ValueError('Freeze matching protocol with --register before simulation')
    (OUT/'raw').mkdir(exist_ok=True)
    tasks=[(s,v,c,q,m) for v in SPEEDS for s in SEEDS for c in CAPS for q in QOS for m in METHODS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(collect,tasks))
    summarize(tasks);print('Validated',len(tasks),'rollouts',flush=True)
if __name__=='__main__':main()
