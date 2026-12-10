"""Transfer the frozen 107500-panel actors unchanged to the locked hard-QoS development regime."""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import torch
from scripts.audit_qos_learned import (ACTORS, SEEDS, SPEEDS, ANCHORS, reference, configure, initial_state_digest,
    shared_network, center_and_weights, SeparatePolicyActor, RMAPPOPolicy, resolve_fixed_action,
    report_features, base_scores, branches, action_menu)
from scripts.calibrate_hard_qos import OUT as CAL, LOCKED, POLICIES, make_env, write
from scripts.confirm_sequential_decoder import TEACHER, POLICIES as RIDGE

OUT = ROOT/'analysis_outputs/hard_qos/frozen_transfer'
CONFIG = ROOT/'configs/paper_mobile_hard_qos.json'
CHANGES = ('backhaul_lo','backhaul_hi','rate_req_lo_mbps','rate_req_hi_mbps')


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell_path(v, seed, method):
    return OUT/f'v{v}'/f'{method}_s{seed}'


@torch.inference_mode()
def cell(task):
    torch.set_num_threads(1)
    v, seed, method = task
    locked = json.loads(CONFIG.read_text())
    reg = locked['environment']
    legacy, _ = reference(task)
    cfg = legacy['config'].copy()
    if any(cfg.get(k) != val for k,val in reg.items() if k not in (*CHANGES,'reward_mode')):
        raise ValueError(f'Unexpected change in radio or observation configuration: {task}')
    cfg.update({k:reg[k] for k in CHANGES})
    e = legacy | dict(config=cfg)
    env,_ = configure(e,seed)
    hashpath=ROOT/'analysis_outputs/hard_qos/learned/cells'/f'v{v}'/f'{method}_s{seed}'/'checkpoint_sha256.json'
    expected_weights=json.loads(hashpath.read_text())
    directory = Path(legacy['run_dir'])/'models'
    for i in range(30):
        file=directory/f'actor_agent{i}.pt'
        if file_hash(file)!=expected_weights[file.name]:
            raise ValueError(f'Frozen weights changed: {file}')
    if method=='original':
        policies=[]
        for i in range(30):
            policy=RMAPPOPolicy(Namespace(**legacy['config']),env.observation_space[i],env.share_observation_space[i],
                                env.action_space[i],device=torch.device('cpu'))
            policy.actor.load_state_dict(torch.load(directory/f'actor_agent{i}.pt',map_location='cpu',weights_only=True))
            policy.actor.eval()
            policies.append(policy)
        actor=SeparatePolicyActor(policies,torch.device('cpu'),30)
    else:
        net=shared_network(env,legacy)
        center,w,b=center_and_weights(net,v)
        adapter=np.zeros((20,9))
    names=list(env.env.action_names)
    enc=np.eye(9,dtype=np.float32)
    results=[]
    saved_actions=[]
    saved_slots=[]
    tol=locked['objective']['capacity_roundoff_mbps']
    for sid in LOCKED:
        env,obs=configure(e,sid)
        core=env.env
        new_ref=make_env(sid,v,**reg)
        digest=initial_state_digest(env)
        if digest!=initial_state_digest(new_ref):
            raise ValueError('Initial state differs from the independently constructed new configuration')
        new_ref.close()
        # The calibration cache was generated on the same physical draws at the previous ranges,
        # then projected onto the new operating point. Match its prefix and all 200 realized channels.
        old_ref=make_env(sid,v)
        old=old_ref.env
        trace=hashlib.sha256(old.aps_xy.tobytes()+old.backhaul_caps.tobytes()+old._rate_req_mbps.tobytes())
        old_ref.close()
        original_draw=core._radio.channel_pair
        def observed_draw(start,end):
            pair=original_draw(start,end)
            trace.update(core.users_xy.tobytes())
            trace.update(pair[1].tobytes())
            return pair
        core._radio.channel_pair=observed_draw
        if method=='original':
            actor.reset()
        else:
            anchor=resolve_fixed_action(env,ANCHORS[v])[1]
        rng=np.random.default_rng([71104,sid])
        entries=[]
        chosen=[]
        q=core._rate_req_mbps.copy()
        cap=core.backhaul_caps.copy()/(1e6*core.paper_parameters.paper_xi)
        for _ in range(200):
            if method=='original':
                act=actor.act(obs).reshape(-1)
            else:
                ap=report_features(core)
                score=base_scores(net,center,w,b,obs,ap)
                act=branches(action_menu(core),core._candidate_ap_order(),ap,anchor,
                             rng.permutation(30),score,w[-20:],adapter)[0][0]
            obs,_,_,_=env.step_compact(enc[act])
            chosen.append(act)
            m=core._last_physical_metrics
            rates=m['rate']/1e6
            air=m['rate_pre']/1e6
            carried=rates@m['served_by_ap']
            excess=carried-cap
            failed=rates<q
            limited=air-rates>1e-8
            entries.append((rates.sum(),air.sum(),failed.sum(),(excess>tol).sum(),limited.sum(),
                            (m['offered_load']/1e6>cap).sum(),np.maximum(q-rates,0).max(),excess.clip(min=0).max()))
        # Compare post-run only. Cached candidate actions and outcomes never enter a decision.
        chosen=np.asarray(chosen,dtype=np.uint8)
        entries=np.asarray(entries)
        rate,air,miss,post,limited,attempt,deficit,excess=entries.T
        feasible=(miss==0)&(post==0)
        with np.load(CAL/'scenarios'/f's{sid}_v{v}.npz',allow_pickle=False) as cache:
            if trace.hexdigest()!=str(cache['trace_sha256']):
                raise ValueError(f'Physical trace mismatch {task} scene {sid}')
            np.testing.assert_allclose(cap,150+150*cache['cap_q'],rtol=0,atol=1e-10)
            np.testing.assert_allclose(q,.1+.4*cache['req_q'],rtol=0,atol=1e-12)
            ref_act=cache['actions'][POLICIES.index(locked['causal_reference_by_speed'][str(v)])]
        counts=np.bincount(chosen.ravel(),minlength=9)
        results.append(dict(method=method,speed=v,training_seed=seed,scenario=sid,initial_digest=digest,
                       calibration_trace_sha256=trace.hexdigest(),steps=200,feasible_steps=int(feasible.sum()),
                       full_trajectory=int(feasible.all()),miss_ue_steps=int(miss.sum()),
                       post_over_ap_steps=int(post.sum()),offered_over_ap_steps=int(attempt.sum()),
                       any_offered_over_steps=int((attempt>0).sum()),any_throttled_steps=int((limited>0).sum()),
                       throttled_ue_steps=int(limited.sum()),sum_mbps=rate.mean(),air_mbps=air.mean(),
                       max_shortfall_mbps=deficit.max(),max_capacity_excess_mbps=excess.max(),
                       lost_mbps=(air-rate).mean(),feasible_sum_mbps_steps=rate[feasible].sum(),
                       different_new_reference_decisions=int((chosen!=ref_act).sum()),
                       different_old_anchor_decisions=int((chosen!=names.index(ANCHORS[v])).sum()),
                       **{k:int(n) for k,n in zip(names,counts)}))
        saved_actions.append(chosen)
        saved_slots.append(entries)
        env.close()
    path=cell_path(*task)
    path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/'trajectories.npz',scenarios=LOCKED,actions=saved_actions,slots=saved_slots,
        columns=['delivered_mbps','air_mbps','failed_ues','overloaded_carried_aps','throttled_ues',
                 'overloaded_offered_aps','max_ue_deficit_mbps','max_ap_excess_mbps'])
    write(path/'provenance.json',dict(actor_sha256=expected_weights,source_run=legacy['run_dir'],
         environment_changes={k:[legacy['config'][k],cfg[k]] for k in CHANGES},config_sha256=file_hash(CONFIG)))
    write(path/'scenarios.json',results)
    return task


def summarize(tasks):
    records=[]
    paired={}
    with (CAL/'locked_validation_cap_effects.csv').open(newline='') as f:
        reference_rows={(int(r['speed']),int(r['seed'])):r for r in csv.DictReader(f)
                        if r['method']=='causal' and float(r['cap_lo'])==150 and float(r['cap_hi'])==300}
    if len(reference_rows)!=len(SPEEDS)*len(LOCKED):
        raise ValueError('Incomplete paired causal reference')
    for t in tasks:
        p=cell_path(*t)
        if json.loads((p/'provenance.json').read_text())['config_sha256']!=file_hash(CONFIG):
            raise ValueError('Cached result uses different operating point')
        rows=json.loads((p/'scenarios.json').read_text())
        if [r['scenario'] for r in rows]!=list(LOCKED):
            raise ValueError('Missing trajectories')
        with np.load(p/'trajectories.npz') as data:
            np.testing.assert_array_equal(data['scenarios'],LOCKED)
            if data['actions'].shape!=(20,200,30) or data['slots'].shape!=(20,200,8):
                raise ValueError('Incomplete stored trajectory')
            feasible=(data['slots'][:,:,2:4]==0).all(-1)
            np.testing.assert_array_equal(feasible.sum(1),[r['feasible_steps'] for r in rows])
            np.testing.assert_allclose(data['slots'][:,:,0].mean(1),[r['sum_mbps'] for r in rows])
        for r in rows:
            key=(r['speed'],r['scenario'])
            hashes=(r['initial_digest'],r['calibration_trace_sha256'])
            if (r['speed'],r['training_seed'],r['method'])!=t or paired.setdefault(key,hashes)!=hashes:
                raise ValueError('Unpaired exogenous trajectory')
            ref=reference_rows[key]
            r['reference_sum_mbps']=float(ref['sum_mbps'])
            r['reference_feasible_steps']=int(ref['feasible_steps'])
            r['common_full']=int(r['full_trajectory'] and r['reference_feasible_steps']==200)
            r['descriptive_delta_vs_reference_mbps']=r['sum_mbps']-r['reference_sum_mbps']
        records.extend(rows)
    summary=[]
    for v in SPEEDS:
        for m in ACTORS:
            group=[r for r in records if r['speed']==v and r['method']==m]
            total=lambda k:sum(r[k] for r in group)
            steps=total('steps')
            met=total('feasible_steps')
            names=[k for k in group[0] if k=='NC' or k.startswith(('JT_L','CB_L'))]
            assert len(group)==100 and sum(total(k) for k in names)==steps*30
            valid=[r['sum_mbps'] for r in group if r['full_trajectory']]
            common=[r['descriptive_delta_vs_reference_mbps'] for r in group if r['common_full']]
            summary.append(dict(method=m,speed=v,steps=steps,feasible_steps=met,full_trajectories=len(valid),
                reference_sum_mbps=total('reference_sum_mbps')/len(group),
                descriptive_delta_vs_reference_mbps=total('descriptive_delta_vs_reference_mbps')/len(group),
                common_full_trajectories=len(common),
                common_full_delta_vs_reference_mbps=float(np.mean(common)) if common else None,
                trajectories=len(group),descriptive_sum_mbps=total('sum_mbps')/len(group),
                full_feasible_mean_sum_mbps=float(np.mean(valid)) if valid else None,
                feasible_slot_mean_sum_mbps=total('feasible_sum_mbps_steps')/met if met else None,
                air_mbps=total('air_mbps')/len(group),lost_mbps=total('lost_mbps')/len(group),
                any_offered_over_fraction=total('any_offered_over_steps')/steps,
                any_throttled_fraction=total('any_throttled_steps')/steps,
                throttled_ue_fraction=total('throttled_ue_steps')/(30*steps),
                max_shortfall_mbps=max(r['max_shortfall_mbps'] for r in group),
                actual_over_ap_steps=total('post_over_ap_steps'),
                different_new_reference_fraction=total('different_new_reference_decisions')/(30*steps),
                different_old_anchor_fraction=total('different_old_anchor_decisions')/(30*steps),
                **{k:total(k)/(30*steps) for k in names}))
    for name,rows in [('scenarios',records),('summary',summary)]:
        with (OUT/f'{name}.csv').open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    write(OUT/'summary.json',summary)
    print(f'Verified {len(records)} trajectories and {len(paired)} physical traces',flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    registration=json.loads((CAL/'locked_validation_registration.json').read_text())
    if registration['config_sha256']!=file_hash(CONFIG) or registration['seeds']!=list(LOCKED):
        raise ValueError('Different reference registration')
    freeze=ROOT/'reports/paper-mobile/sequential-confirmation/freeze.json'
    frozen=json.loads(freeze.read_text())
    assets={'teacher_sha256':file_hash(TEACHER),'ridge_archive_sha256':file_hash(RIDGE)}
    if any(frozen[key]!=value for key,value in assets.items()):
        raise ValueError('Frozen decoder inputs changed')
    protocol=dict(phase='frozen-policy transfer on locked development scenarios',training=False,
                  tuning=False,train_seeds=SEEDS,scenarios=LOCKED,speeds=SPEEDS,capacity_qos_only=CHANGES,
                  config_sha256=file_hash(CONFIG),calibration_registration_sha256=file_hash(CAL/'locked_validation_registration.json'),
                  policy_freeze_sha256=file_hash(freeze),script_sha256=file_hash(Path(__file__)),**assets)
    write(OUT/'protocol.json',protocol)
    tasks=[(v,s,a) for s in SEEDS for v in SPEEDS for a in ACTORS]
    todo=[t for t in tasks if not (cell_path(*t)/'scenarios.json').is_file()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(cell,t) for t in todo]
        for job in as_completed(jobs):
            print(job.result(),flush=True)
    summarize(tasks)


if __name__=='__main__':
    main()
