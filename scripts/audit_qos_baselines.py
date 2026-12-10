"""Replay the already-used 107500 panel and retain all UE/AP slot measurements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from contextlib import nullcontext
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest, resolve_fixed_action
from scripts.confirm_sequential_baselines import ANCHORS, SCENES, SPEEDS, load_base, read_json, write_json
from scripts.diagnose_paper_joint_search import search
from scripts.probe_paper_causal_channel_search import action_menu, draw_channels

RUN = ROOT / 'analysis_outputs/paper_mobile/sequential_confirmation_107500'
OUT = ROOT / 'analysis_outputs/hard_qos/baselines'
FIXED = ('CB_L5', 'NC', 'JT_L2')


def settled_feasibility(row):
    """Upgrade cached diagnostics without rerunning previously verified decisions."""
    if 'without_throttling_feasible_slots' not in row:
        row['without_throttling_feasible_slots'] = row['feasible_slots']
        row['without_throttling_trajectory_feasible'] = row['strict_trajectory_feasible']
        if row['settled_budget_violations_gt_1e_9_mbps']:
            raise ValueError('A settled AP budget violation needs slot-level reinspection')
        row['feasible_slots'] = row['all_ue_qos_slots']
        row['strict_trajectory_feasible'] = row['all_qos_trajectory']
    return row


def replay(task):
    policy, speed, seed = task
    torch.set_num_threads(1)
    base, _ = load_base(RUN, speed)
    scene = next(s for s in base['scenarios'] if s['scenario_seed'] == seed)
    directory = OUT / policy / f'v{speed}'
    path = directory / f'{seed}.json'
    npz = path.with_suffix('.npz')
    if path.exists() and npz.exists():
        return settled_feasibility(read_json(path))
    if policy == 'planner':
        archived = read_json(RUN / 'baselines.json')['records']['planner'][f'planner:{speed}:{seed}']
        expected, digest = archived['planner_mbps'], archived['digest']
    else:
        archive = RUN.parent / 'sequential_speed_fixed' / f'v{speed}_{policy}.json'
        archived = next(s for s in read_json(archive) if s['scene'] == seed)
        expected, digest = archived['mbps'], archived['digest']
    env = IICMSMobileDiscreteActionEnv()
    env.configure(argparse.Namespace(**(base['config'] | {'seed': seed})))
    env.reset()
    core = env.env
    if digest != initial_state_digest(env) or digest != scene['initial_state_digest']:
        raise ValueError(f'Initial state mismatch {task}')
    rng = np.random.default_rng(56179)
    n, m, t = env.num_agent, core.ap_num, 200
    rate = np.empty((t,n))
    air, req = np.empty_like(rate), np.empty_like(rate)
    offered, settled = np.empty((t,m)), np.empty((t,m))
    actions = np.empty((t,n),dtype=np.uint8)
    serving = np.empty((t,n,m),dtype=bool)
    cap = core._radio.capacity / core._radio.params.paper_xi / 1e6
    action = resolve_fixed_action(env, ANCHORS[speed] if policy=='planner' else policy)[1]
    eye = np.eye(len(core.action_names),dtype=np.float32)
    for i in range(t):
        if policy == 'planner':
            report = core._radio_report
            if report.ready_at > core._radio.time + 1e-9:
                raise ValueError('Unarrived CSI report')
            pair = draw_channels(report, core.antennas_per_ap, 8, rng)
            _, _, profile, budget = search(core, pair, action_menu(core), action, rng.permutation(n),
                                            'cuda', rounds=1)
            if budget != 271:
                raise ValueError('Unregistered planner budget')
            actions[i] = profile
        else:
            actions[i].fill(action)
        _, _, _, infos = env.step(eye[actions[i]])
        metrics = core._last_physical_metrics
        rate[i] = metrics['rate'] / 1e6
        air[i] = metrics['rate_pre'] / 1e6
        req[i] = [row['rate_requirement_mbps'] for row in infos]
        offered[i] = metrics['offered_load'] / 1e6
        settled[i] = metrics['effective_load'] / 1e6
        serving[i] = metrics['served_by_ap']
        np.testing.assert_allclose(rate[i], [row['inst_rate']/1e6 for row in infos], rtol=1e-12)
    np.testing.assert_allclose(np.einsum('tu,tum->tm',rate,serving),settled,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(np.einsum('tu,tum->tm',air,serving),offered,rtol=1e-12,atol=1e-12)
    over, miss = offered > cap, rate < req
    settled_excess = settled - cap
    if settled_excess.max() > 1e-9:
        raise ValueError(f'Settled budget exceeded: {task} {settled_excess.max()} Mbps')
    mbps, raw = rate.sum(axis=1).mean(), air.sum(axis=1).mean()
    np.testing.assert_allclose(mbps,expected,rtol=1e-10,atol=1e-8)
    if policy=='planner':
        counts = dict(zip(core.action_names,np.bincount(actions.ravel(),minlength=len(eye)).tolist()))
        if counts != archived['action_counts']:
            raise ValueError(f'Archived actions differ: {task}')
    good = ~miss.any(axis=1)
    admissible = ~over.any(axis=1)
    air_pass = (air >= req).all(axis=1)
    min_copy_load = np.einsum('tu,tum->tm',req,serving)
    copy_pass = (min_copy_load <= cap).all(axis=1)
    row = dict(all_air_above_q_slots=int(air_pass.sum()), all_min_copy_load_within_capacity_slots=int(copy_pass.sum()),
               both_air_and_min_copy_pass_slots=int((air_pass&copy_pass).sum()), speed=speed,policy=policy,scene=seed,digest=digest,steps=t,ue_count=n,ap_count=m,
               sum_rate_mbps=float(mbps),archived_mbps=expected,air_mbps=float(raw),
               delivery_loss_mbps=float(raw-mbps),delivery_loss_fraction=float(1-mbps/raw),
               all_ue_qos_slots=int(good.sum()),offered_overload_slots=int((~admissible).sum()),
               offered_overloaded_ap_slots=int(over.sum()),overloaded_ap_slot_fraction=float(over.mean()),
               missed_ue_slots=int(miss.sum()),missed_ue_ids=np.flatnonzero(miss.any(axis=0)).tolist(),
               missed_slots_by_ue=miss.sum(axis=0).tolist(),feasible_slots=int((good&admissible).sum()),
               all_qos_trajectory=bool(good.all()),strict_trajectory_feasible=bool((good&admissible).all()),
               settled_max_excess_mbps=float(np.maximum(settled_excess,0).max()),
               settled_budget_violations_gt_1e_9_mbps=int((settled_excess>1e-9).sum()))
    directory.mkdir(parents=True,exist_ok=True)
    tmp=npz.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,delivered_mbps=rate,air_mbps=air,required_mbps=req,
                        offered_mbps=offered,settled_mbps=settled,capacity_over_xi_mbps=cap,
                        action_indices=actions,serving_mask=serving)
    os.replace(tmp,npz)
    settled_feasibility(row)
    write_json(path,row)
    return row


def verify_slot_archive(row):
    path = OUT/row['policy']/f"v{row['speed']}"/f"{row['scene']}.npz"
    with np.load(path,allow_pickle=False) as data:
        rates, air = data['delivered_mbps'], data['air_mbps']
        req, cap = data['required_mbps'], data['capacity_over_xi_mbps']
        serving = data['serving_mask']
        offered = np.einsum('tu,tum->tm',air,serving)
        carried = np.einsum('tu,tum->tm',rates,serving)
        np.testing.assert_allclose(offered,data['offered_mbps'],rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(carried,data['settled_mbps'],rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(rates.sum(axis=1).mean(),row['sum_rate_mbps'],rtol=1e-12)
        meets_qos = (rates >= req).all(axis=1)
        settled_ok = (carried <= cap+1e-9).all(axis=1)
        offered_ok = (offered <= cap).all(axis=1)
        possible_air = (air >= req).all(axis=1)
        possible_ap = (np.einsum('tu,tum->tm',req,serving) <= cap).all(axis=1)
        expected = dict(feasible_slots=(meets_qos & settled_ok).sum(),
                        strict_trajectory_feasible=(meets_qos & settled_ok).all(),
                        without_throttling_feasible_slots=(meets_qos & offered_ok).sum(),
                        offered_overloaded_ap_slots=(offered>cap).sum(),
                        missed_ue_slots=(rates<req).sum(),
                        both_air_and_min_copy_pass_slots=(possible_air & possible_ap).sum())
        if any(row[name] != value for name,value in expected.items()):
            raise ValueError(f'Invalid constraint counts in {path}')
        if not np.array_equal(row['missed_slots_by_ue'],(rates<req).sum(axis=0)):
            raise ValueError(f'Invalid UE miss counts in {path}')


def summarize(panel):
    report = ROOT / 'reports/paper-mobile/sequential-confirmation'
    def csv_rows(name):
        with (report/name).open(encoding='utf-8-sig',newline='') as stream:
            return list(csv.DictReader(stream))
    if panel=='fixed':
        archive={(r['policy'],int(r['speed']),int(r['scene'])):(r['digest'],float(r['mbps']))
                 for r in csv_rows('speed-fixed-scenes.csv')}
    else:
        archive={('planner',int(r['speed']),int(r['scenario'])):(r['digest'],float(r['sum_rate_mbps']))
                 for r in csv_rows('scenarios.csv') if r['method']=='planner'}
    points={(r['policy'],int(r['x'])):float(r['mean_mbps']) for r in
            csv_rows('sum-rate-vs-speed-six-policies-points.csv')}
    groups=[]
    panel_rows=[]
    for policy in (FIXED if panel=='fixed' else ('planner',)):
        for speed in SPEEDS:
            rows=[read_json(OUT/policy/f'v{speed}'/f'{scene}.json') for scene in SCENES]
            for row in rows:
                if 'without_throttling_feasible_slots' not in row:
                    settled_feasibility(row)
                    write_json(OUT/policy/f'v{speed}'/f"{row['scene']}.json", row)
                verify_slot_archive(row)
                digest, expected=archive[policy,speed,row['scene']]
                if digest!=row['digest']:
                    raise ValueError('Published digest mismatch')
                np.testing.assert_allclose(row['sum_rate_mbps'],expected,atol=1e-8,rtol=1e-10)
            panel_rows.extend(rows)
            total = lambda name: sum(r[name] for r in rows)
            mbps=total('sum_rate_mbps')/len(rows)
            if panel=='fixed':
                np.testing.assert_allclose(mbps,points[policy,speed],atol=1e-8,rtol=1e-10)
            air=total('air_mbps')/len(rows)
            groups.append(dict(policy=policy,speed=speed,scenes=len(rows),slots=total('steps'),
                sum_rate_mbps=mbps,air_mbps=air,delivery_loss_mbps=air-mbps,
                pooled_loss_fraction=1-mbps/air,
                offered_overload_slots=total('offered_overload_slots'),
                offered_overloaded_ap_slots=total('offered_overloaded_ap_slots'),
                ap_slots=sum(r['ap_count']*r['steps'] for r in rows),
                missed_ue_slots=total('missed_ue_slots'),ue_slots=sum(r['ue_count']*r['steps'] for r in rows),
                all_ue_qos_slots=total('all_ue_qos_slots'),feasible_slots=total('feasible_slots'),
                all_air_above_q_slots=total('all_air_above_q_slots'),
                all_min_copy_load_within_capacity_slots=total('all_min_copy_load_within_capacity_slots'),
                both_air_and_min_copy_pass_slots=total('both_air_and_min_copy_pass_slots'),
                strict_feasible_scenes=total('all_qos_trajectory'),
                without_throttling_feasible_slots=total('without_throttling_feasible_slots'),
                without_throttling_feasible_scenes=total('without_throttling_trajectory_feasible'),
                settled_max_excess_mbps=max(r['settled_max_excess_mbps'] for r in rows),
                settled_budget_violations_gt_1e_9_mbps=total('settled_budget_violations_gt_1e_9_mbps')))
    write_json(OUT/f'{panel}_scenes.json',panel_rows)
    write_json(OUT/f'{panel}_by_speed.json',groups)
    return groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=['planner','fixed','summarize-fixed','summarize-planner'])
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--scene-start', type=int, default=SCENES[0])
    p.add_argument('--scene-end', type=int, default=SCENES[-1])
    args=p.parse_args()
    if args.panel.startswith('summarize-'):
        summarize(args.panel.split('-')[1])
        return
    policies=('planner',) if args.panel=='planner' else FIXED
    if args.scene_start not in SCENES or args.scene_end not in SCENES or args.scene_end < args.scene_start:
        p.error('Requested scenes must be an ordered subset of the registered panel')
    scenes = range(args.scene_start,args.scene_end+1)
    tasks=[(policy,v,s) for s in scenes for v in SPEEDS for policy in policies]
    with ProcessPoolExecutor(args.jobs) if args.jobs>1 else nullcontext() as pool:
        rows=[]
        for row in (map(replay,tasks) if pool is None else pool.map(replay,tasks)):
            print(row['policy'],row['speed'],row['scene'],row['sum_rate_mbps'],flush=True)
            rows.append(row)
    if len(scenes) == len(SCENES):
        summarize(args.panel)


if __name__=='__main__':
    main()
