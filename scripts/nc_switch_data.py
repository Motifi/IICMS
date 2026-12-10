"""Predecision NC switch menu and same-channel counterfactual labels for 15 m/s."""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for var in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from envs.physical_downlink import Schedule
from scripts.qos_candidate_radio import radio_label,ap_weakest_ratio

OUT=ROOT/'analysis_outputs/nc_switch'
CONFIG=ROOT/'configs/paper_mobile_hard_qos.json'
SPLITS={'train':range(521000,521048),'val':range(522000,522016)}
STEPS=tuple(range(4,200,10))
MENU_NAMES=('NC',*[f'strong{k}_CB_L{l}' for l in (2,5) for k in (1,3,6,12)],
            'weak1_CB_L2','weak1_JT_L2','strong1_JT_L2')


def menu(obs,req,cap,names):
    """Fixed 12 NC-anchored proposals; only latest arrived report and known contracts."""
    req=np.asarray(req)
    cap=np.asarray(cap)
    frames=np.asarray(obs).reshape(len(req),-1,16)
    f=frames[:,-1]
    ap=f[:,11:16].astype(int)-1
    if np.any((ap<0)|(ap>=len(cap))) or np.any(req<=0) or np.any(cap<=0):
        raise ValueError('Expected five valid current AP identities and positive contracts')
    ratio=f[:,0]*100/req
    weak=np.argsort(ratio,kind='stable')
    primary=ap[:,0]
    # Discount a high-margin UE when its serving AP carries a vulnerable UE
    # or reports heavy utilization. This is a priority heuristic, not a feasibility mask.
    shared=(primary[:,None]==primary[weak[:3]][None,:]).sum(axis=1)
    utilization=f[:,6]*100/cap[primary]
    strong=np.argsort(-np.log1p(ratio)+np.log1p(shared)+np.log1p(utilization),kind='stable')
    names=list(names)
    actions=np.full((len(MENU_NAMES),len(req)),names.index('NC'),dtype=np.int64)
    row=1
    for size in (2,5):
        for count in (1,3,6,12):
            actions[row,strong[:count]]=names.index(f'CB_L{size}')
            row+=1
    for j,(target,action) in enumerate([(weak[0],'CB_L2'),(weak[0],'JT_L2'),(strong[0],'JT_L2')],start=row):
        actions[j,target]=names.index(action)
    return actions,list(MENU_NAMES)


def labelled(core,schedules,estimate,actual):
    air,rates,offered=map(np.stack,zip(*[radio_label(estimate,actual,s,core._radio) for s in schedules]))
    serving=np.stack([s.serving for s in schedules])
    cap=core.backhaul_caps/1e6
    req=core._rate_req_mbps
    xi=core.paper_parameters.paper_xi
    exp_ratio=(rates/req).min(-1)
    ratio=ap_weakest_ratio(air,serving,req,cap,xi)
    error=abs(ratio-exp_ratio).max()
    np.testing.assert_allclose(ratio,exp_ratio,rtol=1e-12,atol=1e-12)
    excess=(np.einsum('ck,ckm->cm',rates,serving)-cap/xi).max(axis=1)
    if np.any(excess>1e-8):
        raise ValueError('Post-settlement AP budget exceeded')
    margin=(rates-req).min(axis=-1)
    labels=dict(sum_mbps=rates.sum(axis=1),margin_mbps=margin,feasible=margin>=0,
                worst_ratio=ratio,air_sum_mbps=air.sum(axis=1),air_feasible=(air>=req).all(axis=1),
                ap_limited=(offered>cap/xi+1e-8).any(axis=1),max_ap_excess_mbps=excess)
    return labels,rates,air,error


def collect(task):
    split,seed=task
    if seed not in SPLITS[split]:
        raise ValueError('Undeclared scenario')
    core_env=IICMSMobileDiscreteActionEnv()
    settings=json.loads(CONFIG.read_text())['environment']
    core_env.configure(argparse.Namespace(**(settings|dict(seed=seed,ue_speed=15,num_aps=30))))
    obs=core_env.reset().reshape(30,4,16)
    core=core_env.env; names=list(core.action_names)
    fixed=np.repeat(np.arange(len(names))[:,None],30,axis=1)
    nc=names.index('NC'); onehot=np.eye(len(names))[fixed[nc]]
    sample_pair=core._radio.channel_pair
    def capture(*a):
        capture.pair=sample_pair(*a)
        return capture.pair
    core._radio.channel_pair=capture
    rows=defaultdict(list);errors=[]
    for t in range(200):
        probe=t in STEPS
        if probe:
            actions,menu_names=menu(obs,core._rate_req_mbps,core.backhaul_caps/1e6,names)
            both=np.vstack([actions,fixed])
            # Deduplicate NC. The nine universal baselines are a separate comparison set.
            distinct,where=np.unique(both,axis=0,return_inverse=True)
            schedules=[Schedule.from_clusters(np.array([core.joint_actions[i][0] for i in a]),
                          core._clusters_for_actions(a),core.ap_num) for a in distinct]
            rows['obs'].append(obs.copy());rows['step'].append(t);rows['actions'].append(actions.astype(np.uint8))
        obs=core_env.step_compact(onehot)[0].reshape(30,4,16)
        if not probe: continue
        lab,rates,air,error=labelled(core,schedules,*capture.pair)
        ref=core._last_physical_metrics
        np.testing.assert_allclose(rates[where[0]],ref['rate']/1e6,rtol=1e-12,atol=1e-9)
        np.testing.assert_allclose(air[where[0]],ref['rate_pre']/1e6,rtol=1e-12,atol=1e-9)
        for k,x in lab.items():
            rows[k].append(x[where[:len(actions)]])
            rows['fixed_'+k].append(x[where[len(actions):]])
        errors.append(error)
    path=OUT/split/f's{seed}.npz'
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**rows,req=core._rate_req_mbps,cap=core.backhaul_caps/1e6,menu_names=menu_names,
                        action_names=names,scene=seed,max_identity_error=max(errors))
    tmp.replace(path);core_env.close()


def audit(split):
    fields=['feasible','sum_mbps','margin_mbps','air_sum_mbps','air_feasible','ap_limited','max_ap_excess_mbps',
            'fixed_feasible','fixed_sum_mbps','max_identity_error']
    vals=defaultdict(list)
    for seed in SPLITS[split]:
        with np.load(OUT/split/f's{seed}.npz') as d:
            for key in fields: vals[key].append(d[key])
    v={k:np.stack(x) if k=='max_identity_error' else np.concatenate(x) for k,x in vals.items()}
    ok=v['feasible'];sr=v['sum_mbps'];base=ok[:,0];any_ok=ok.any(1)
    oracle=np.where(ok,sr,-np.inf).max(axis=1)
    positive=base & (oracle>sr[:,0]+1e-8)
    return dict(slots=len(base),nc_failed=int((~base).sum()),repairable=int((~base&any_ok).sum()),
                menu_no_feasible=int((~any_ok).sum()),nc_safe_positive_gain_available=int(positive.sum()),
                mean_gain_on_nc_safe_mbps=float((oracle[base]-sr[base,0]).mean()),
                nc_mean_mbps=sr[:,0].mean(),max_identity_error=float(v['max_identity_error'].max()),
                max_ap_excess_mbps=float(v['max_ap_excess_mbps'].max()),
                menu_candidate_ap_throttled_fraction=float(v['ap_limited'].mean()),
                menu_air_pass_lost_to_backhaul=int((v['air_feasible']&~ok).sum()),
                candidate_count=len(MENU_NAMES),fixed_count=v['fixed_feasible'].shape[-1],
                fixed_any_feasible=int(v['fixed_feasible'].any(axis=1).sum()),
                actions={name:dict(mean_sr_mbps=sr[:,i].mean(),mean_delta_mbps=(sr[:,i]-sr[:,0]).mean(),
                    rescued=int((~base&ok[:,i]).sum()),harmed=int((base&~ok[:,i]).sum()),
                    ap_throttled_fraction=v['ap_limited'][:,i].mean()) for i,name in enumerate(MENU_NAMES)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    for split in SPLITS:(OUT/split).mkdir(parents=True,exist_ok=True)
    protocol=dict(seeds={k:list(v) for k,v in SPLITS.items()},sample_steps=STEPS,reference='NC',
                  menus=MENU_NAMES,condition='30 AP / 30 UE / 15 m/s / 200 half-second slots',
                  config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                  menu_inputs='Latest arrived UE delivered rate, primary AP identity, reported primary AP load, known AP capacity and UE floor; stable UE index tie-break',
                  targets='Single-slot counterfactual outcomes on same realized radio, fixed NC history; homogeneous 9-action baseline labels prefixed fixed_ follow action_names.')
    (OUT/'collection_protocol.json').write_text(json.dumps(protocol,indent=2))
    tasks=[(k,seeds[i]) for i in range(48) for k,seeds in SPLITS.items() if i<len(seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(collect,tasks))
    result={split:audit(split) for split in SPLITS}
    (OUT/'collection_audit.json').write_text(json.dumps(result,indent=2))
    print({k:{n:x for n,x in v.items() if n!='actions'} for k,v in result.items()})
if __name__=='__main__':main()
