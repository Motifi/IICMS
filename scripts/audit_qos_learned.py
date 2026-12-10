"""Replay the registered sequential confirmation panel, measuring per-slot hard feasibility."""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from algorithms.algorithm.rMAPPOPolicy import RMAPPOPolicy
from evaluate_iicms import initial_state_digest, resolve_fixed_action
from scripts.confirm_sequential_decoder import (ACTORS, RUN, SEEDS, SPEEDS, SCENES, ANCHORS,
                                               center_and_weights, configure, shared_network)
from scripts.train_sequential_credit import action_menu, base_scores, branches, report_features
from utils.policy_evaluation import SeparatePolicyActor

OUT = ROOT/'analysis_outputs/hard_qos/learned'
REPORT = ROOT/'reports/paper-mobile/sequential-confirmation/scenarios.csv'
AP_TOL_BPS = 1e-6


def reference(task):
    speed,seed,method = task
    record = json.loads((RUN/'decoded'/f'v{speed}/{method}_s{seed}.json').read_text())
    with REPORT.open(newline='',encoding='utf-8-sig') as f:
        rows = {int(row['scenario']): row for row in csv.DictReader(f)
                if row['method']==method and int(row['training_seed'])==seed and int(row['speed'])==speed}
    if list(rows)!=SCENES or [s['scenario_seed'] for s in record['scenarios']]!=SCENES:
        raise ValueError(f'Missing scenarios in {task}')
    return record,rows


def location(task):
    v,s,a=task
    return OUT/'cells'/f'v{v}'/f'{a}_s{s}'


@torch.inference_mode()
def replay(task):
    torch.set_num_threads(1)
    speed,seed,method=task
    e,archive=reference(task)
    folder=location(task)
    folder.mkdir(parents=True,exist_ok=True)
    env,_=configure(e,seed)
    config=e['config']
    if (config['seed'],config['ue_speed'],config['paper_actor'])!=(seed,speed,method):
        raise ValueError('Unexpected checkpoint configuration')
    checks={}
    paths=[Path(e['run_dir'])/'models'/f'actor_agent{i}.pt' for i in range(env.num_agent)]
    for p in paths:
        checks[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    if method=='original':
        policies=[]
        for p in paths:
            policy=RMAPPOPolicy(argparse.Namespace(**config),env.observation_space[0],
                               env.share_observation_space[0],env.action_space[0],device=torch.device('cpu'))
            policy.actor.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
            policy.actor.eval()
            policies.append(policy)
        actor=SeparatePolicyActor(policies,torch.device('cpu'),env.num_agent)
    else:
        net=shared_network(env,e)
        center,w,b=center_and_weights(net,speed)
        adapter=np.zeros((20,9))
    enc=np.eye(9,dtype=np.float32)
    results=[]
    store={key:[] for key in ('ue_rates_bps','ue_air_bps','ap_offered_bps','ap_carried_bps','ap_required_bps','ue_required_bps','ap_budget_bps')}
    for scene in e['scenarios']:
        sid=scene['scenario_seed']
        env,obs=configure(e,sid)
        core=env.env
        digest=initial_state_digest(env)
        if digest!=scene['initial_state_digest'] or digest!=archive[sid]['digest']:
            raise ValueError(f'Initial state mismatch at {task} {sid}')
        q=core._rate_req_mbps.copy()*1e6
        cap=core._radio.capacity.copy()/core.paper_parameters.paper_xi
        rng=np.random.default_rng([71104,sid])
        if method=='original':
            actor.reset()
        else:
            anchor=resolve_fixed_action(env,ANCHORS[speed])[1]
        trajectory={key:[] for key in list(store)[:5]}
        for _ in range(200):
            if method=='original':
                action=actor.act(obs).reshape(-1)
            else:
                ap=report_features(core)
                base=base_scores(net,center,w,b,obs,ap)
                action=branches(action_menu(core),core._candidate_ap_order(),ap,anchor,
                                rng.permutation(env.num_agent),base,w[-20:],adapter)[0][0]
            obs,_,_,_=env.step_compact(enc[action])
            metrics=core._radio_report.metrics
            if core._radio_report.measured_at!=core._radio.time:
                raise ValueError('Delayed monitoring frame')
            delivered=metrics['rate']
            air=metrics['rate_pre']
            serving=metrics['served_by_ap']
            offered=metrics['offered_load']
            carried=metrics['effective_load']
            if not (np.allclose(air@serving,offered,rtol=1e-12,atol=1e-6) and
                    np.allclose(delivered@serving,carried,rtol=1e-12,atol=1e-6)):
                raise ValueError('AP accounting mismatch')
            for key,value in zip(trajectory,(delivered,air,offered,carried,q@serving)):
                trajectory[key].append(value)
        delivered,air,offered,carried,required_ap=[np.stack(v) for v in trajectory.values()]
        sum_rate=float(delivered.sum(1).mean()/1e6)
        error=sum_rate-float(archive[sid]['sum_rate_mbps'])
        if abs(error)>1e-8 or abs(sum_rate-scene['sum_rate_mbps'])>1e-8:
            raise ValueError(f'Rate mismatch {task} {sid}: {error}')
        meets=(delivered>=q).all(1)
        pre=(offered>cap)
        post=(carried>cap+AP_TOL_BPS)
        actual=~post.any(1)
        air_fits=(air>=q).all(1)
        required_fits=(required_ap <=cap+AP_TOL_BPS).all(1)
        results.append(dict(method=method,speed=speed,training_seed=seed,scenario=sid,digest=digest,
            steps=200,sum_rate_mbps=sum_rate,rate_error_mbps=error,
            all_qos_steps=int(meets.sum()),any_offered_over_steps=int(pre.any(1).sum()),
            offered_over_ap_steps=int(pre.sum()),actual_over_ap_steps=int(post.sum()),
            any_actual_over_steps=int(post.any(1).sum()),raw_actual_over_ap_steps=int((carried>cap).sum()),
            max_actual_excess_bps=float(np.maximum(carried-cap,0).max()),ue_shortfall_count=int((delivered<q).sum()),
            throttle_loss_mbps=float((air-delivered).sum(1).mean()/1e6),
            all_air_qos_steps=int(air_fits.sum()),all_required_ap_fit_steps=int(required_fits.sum()),
            air_and_required_ap_fit_steps=int((air_fits&required_fits).sum()),
            all_qos_actual_ap_steps=int((meets&actual).sum()),trajectory_feasible=int((meets&actual).all()),
            trajectory_feasible_without_throttling=int((meets&(~pre.any(1))).all()),
            feasible_without_throttling_steps=int((meets&(~pre.any(1))).sum())))
        for key,values in trajectory.items():
            store[key].append(np.stack(values))
        store['ue_required_bps'].append(q)
        store['ap_budget_bps'].append(cap)
    np.savez_compressed(folder/'slots.npz',scenario_seeds=SCENES,**{k:np.stack(v) for k,v in store.items()})
    (folder/'scenarios.json').write_text(json.dumps(results,indent=2))
    (folder/'checkpoint_sha256.json').write_text(json.dumps(checks,indent=2))
    return str(folder)


def verify_outputs(tasks):
    """Read archived slot tensors and independently rebuild scenario counts."""
    checked = []
    ap_rows = []
    for task in tasks:
        e, archived = reference(task)
        folder = location(task)
        rows = json.loads((folder/'scenarios.json').read_text())
        if [r['scenario'] for r in rows] != SCENES:
            raise ValueError('Incomplete saved scene panel')
        hashes = json.loads((folder/'checkpoint_sha256.json').read_text())
        for ue in range(30):
            name = f'actor_agent{ue}.pt'
            if hashlib.sha256((Path(e['run_dir'])/'models'/name).read_bytes()).hexdigest() != hashes[name]:
                raise ValueError('Checkpoint changed after replay')
        with np.load(folder/'slots.npz',allow_pickle=False) as data:
            np.testing.assert_array_equal(data['scenario_seeds'],SCENES)
            rate, air, offered, carried, required = (data[k] for k in (
                'ue_rates_bps','ue_air_bps','ap_offered_bps','ap_carried_bps','ap_required_bps'))
            q = data['ue_required_bps'][:,None]
            cap = data['ap_budget_bps'][:,None]
            for field in (rate, air, offered, carried, required):
                assert field.shape == (20,200,30) and np.isfinite(field).all()
            assert q.shape == cap.shape == (20,1,30)
            assert (rate >= 0).all() and (air >= rate-AP_TOL_BPS).all()
            assert np.min(offered-carried) >= -AP_TOL_BPS
            violation = rate < q
            post = carried > cap + AP_TOL_BPS
            offered_over = offered > cap
            air_ok = (air>=q).all(2)
            ap_ok = (required<=cap+AP_TOL_BPS).all(2)
            qos_ok = ~violation.any(2)
            checks = dict(all_qos_steps=qos_ok.sum(1),any_offered_over_steps=offered_over.any(2).sum(1),
                          offered_over_ap_steps=offered_over.sum((1,2)),actual_over_ap_steps=post.sum((1,2)),
                          any_actual_over_steps=post.any(2).sum(1),ue_shortfall_count=violation.sum((1,2)),
                          all_air_qos_steps=air_ok.sum(1),all_required_ap_fit_steps=ap_ok.sum(1),
                          air_and_required_ap_fit_steps=(air_ok&ap_ok).sum(1),
                          all_qos_actual_ap_steps=(qos_ok&~post.any(2)).sum(1),
                          trajectory_feasible=(qos_ok&~post.any(2)).all(1))
            for field,expected in checks.items():
                np.testing.assert_array_equal(expected,[r[field] for r in rows])
            np.testing.assert_allclose(rate.sum(2).mean(1)/1e6,[float(archived[s]['sum_rate_mbps']) for s in SCENES],rtol=0,atol=1e-8)
            np.testing.assert_allclose((air-rate).sum(2).mean(1)/1e6,[r['throttle_loss_mbps'] for r in rows],rtol=0,atol=1e-10)
            assert all(r['digest']==archived[r['scenario']]['digest'] for r in rows)
            ap_attempts = offered_over.sum(1)
            ap_post = post.sum(1)
            ap_excess = np.maximum(offered-cap,0).mean(1) / 1e6
            ap_copy_loss = (offered-carried).mean(1) / 1e6
            for scene_i, row in enumerate(rows):
                for ap in range(30):
                    ap_rows.append(dict(method=row['method'],speed=row['speed'],training_seed=row['training_seed'],
                                        scenario=row['scenario'],ap=ap,budget_mbps=cap[scene_i,0,ap]/1e6,
                                        offered_over_steps=ap_attempts[scene_i,ap],actual_over_steps=ap_post[scene_i,ap],
                                        mean_offered_excess_mbps=ap_excess[scene_i,ap],
                                        mean_throttled_copy_mbps=ap_copy_loss[scene_i,ap]))

        checked.extend(rows)
    with (OUT/'ap_diagnostics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=ap_rows[0])
        writer.writeheader()
        writer.writerows(ap_rows)
    manifest = dict(cells=len(tasks),trajectories=len(checked),decisions=sum(r['steps'] for r in checked),
                    max_abs_rate_error_mbps=max(abs(r['rate_error_mbps']) for r in checked),
                    maximum_actual_AP_excess_bps=max(r['max_actual_excess_bps'] for r in checked),
                    verified_checkpoint_files=len(tasks)*30)
    (OUT/'verification.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--verify',action='store_true',help='Read and verify previously saved raw trajectories')
    args=parser.parse_args()
    tasks=[(v,s,a) for s in SEEDS for v in SPEEDS for a in ACTORS]
    if args.verify:
        verify_outputs(tasks)
        return
    for task in tasks:
        e,_=reference(task)
        if not all((Path(e['run_dir'])/'models'/f'actor_agent{i}.pt').is_file() for i in range(30)):
            raise ValueError(f'Missing checkpoint {task}')
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'protocol.json').write_text(json.dumps(dict(speeds=SPEEDS,training_seeds=SEEDS,scenes=SCENES,
        methods=ACTORS,steps=200,ap_carried_and_required_load_tolerance_bps=AP_TOL_BPS,
        rate_replay_tolerance_mbps=1e-8,offered_overload='strict offered > capacity/xi',
        qos='delivered >= own required rate',loss='air minus carried UE rate, JT deduplicated',
        source_table_sha256=hashlib.sha256(REPORT.read_bytes()).hexdigest(),
        counts='per step: 30 UEs and 30 APs; trajectory_feasible requires all 200 steps simultaneously valid',
        npz_axes='[scenario,step,UE or AP]; budgets [scenario,AP] and QoS [scenario,UE]'),indent=2))
    todo=[t for t in tasks if not all((location(t)/f).is_file() for f in ('slots.npz','checkpoint_sha256.json','scenarios.json'))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(replay,t) for t in todo]
        for f in as_completed(fs):
            print(f.result(),flush=True)
    rows=[r for t in tasks for r in json.loads((location(t)/'scenarios.json').read_text())]
    if len(rows)!=1200 or len({(r['speed'],r['training_seed'],r['method'],r['scenario']) for r in rows})!=1200:
        raise ValueError('Incomplete replay')
    with (OUT/'scenarios.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    sums=[]
    for v in SPEEDS:
        for a in ACTORS:
            group=[r for r in rows if r['speed']==v and r['method']==a]
            counts={k:sum(r[k] for r in group) for k in group[0] if k.endswith('steps') or k in ('ue_shortfall_count','trajectory_feasible','trajectory_feasible_without_throttling')}
            sums.append(dict(speed=v,method=a,trajectories=len(group),**counts,
                mean_throttle_loss_mbps=float(np.mean([r['throttle_loss_mbps'] for r in group])),
                max_replay_error_mbps=max(abs(r['rate_error_mbps']) for r in group)))
    (OUT/'summary.json').write_text(json.dumps(sums,indent=2))
    verify_outputs(tasks)


if __name__=='__main__':
    main()
