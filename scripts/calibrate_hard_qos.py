"""Development-only hard-QoS calibration using paired paper-radio realizations."""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import csv
import json
import os
from pathlib import Path
import sys

for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from envs.paper_downlink import feasible_rates, paper_beams
from envs.physical_downlink import Schedule, downlink_links

OUT = ROOT / 'analysis_outputs' / 'hard_qos' / 'calibration'
SPEEDS = (0, 5, 15, 30)
HORIZON = 200
SCREEN = tuple(range(318400, 318406))
CONFIRM = tuple(range(318420, 318424))
LOCKED = tuple(range(318450, 318470))
CAPS = ((30, 80), (50, 200), (100, 250), (150, 300), (250, 450), (350, 650))
QOS = ((.01, .05), (.025, .10), (.05, .25), (.10, .50), (.25, 1), (.5, 1), (.5, 2),
       (1, 2), (1, 4), (2, 4), (2, 8), (2, 20))
FIXED = ('NC', *[f'{kind}_L{size}' for kind in ('CB', 'JT') for size in range(2, 6)])
POLICIES = (*FIXED, 'rssi_adaptive', 'cb_with_weak_jt')
COMMON = dict(radio_model='paper', paper_radio_device='numpy', num_agents=30, num_aps=30,
              antennas_per_ap=4, cluster_sizes='2,3,4,5', slot_dt=.5, objective_horizon=200,
              backhaul_lo=50e6, backhaul_hi=200e6, rate_req_lo_mbps=2., rate_req_hi_mbps=20.,
              ap_min_distance=0., carrier_ghz=1.9, mobility='rwp', csi_aging=1, cluster_policy='dynamic',
              paper_csi_age_ms=1., paper_xi=1., paper_states=16, paper_markov_keep=.9,
              obs_frames=4, reward_mode='paper', shadow_sigma_db=8., shadow_decorrelation_m=50.)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def make_env(seed, speed, **kwargs):
    env = IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**(COMMON | dict(seed=seed, ue_speed=speed) | kwargs)))
    env.reset()
    return env


def actions(env):
    core = env.env
    gain = core.decision_link_gain
    ranked = core._candidate_ap_order()
    best = gain[np.arange(core.agent_num), ranked[:, 0]]
    ratio = best / np.maximum(gain.sum(axis=1) - best, 1e-30)
    choices = {name: core.action_names.index(name) for name in FIXED}
    result = [np.full(core.agent_num, choices[name]) for name in FIXED]
    # Both policies use only arrived large-scale reports. Neither uses capacity,
    # requirement, channel-phase draws or outcomes of a candidate slot.
    rssi = np.select([ratio < .25, ratio < .6, ratio < 2],
                     [choices['JT_L4'], choices['JT_L2'], choices['CB_L4']], choices['NC'])
    weak = np.select([ratio < .45, ratio < 1.2], [choices['JT_L3'], choices['CB_L3']], choices['CB_L5'])
    return np.stack([*result, rssi, weak])


def sample(task):
    seed, speed = task
    path = OUT / 'scenarios' / f's{seed}_v{speed}.npz'
    if path.exists():
        return
    env = make_env(seed, speed)
    core = env.env
    radio = core._radio
    pairs = []
    draw = radio.channel_pair

    def record(*args):
        pair = draw(*args)
        pairs.append(pair)
        return pair

    radio.channel_pair = record
    n = len(POLICIES)
    air = np.empty((n, HORIZON, core.agent_num))
    served = np.empty((n, HORIZON, core.agent_num, core.ap_num), dtype=bool)
    joint_actions = np.empty((n, HORIZON, core.agent_num), dtype=np.uint8)
    upper = np.empty((HORIZON, core.agent_num))
    digest = sha256(core.aps_xy.tobytes() + core.backhaul_caps.tobytes() + core._rate_req_mbps.tobytes())
    for t in range(HORIZON):
        chosen = actions(env)
        schedules = [Schedule.from_clusters(np.array([core.joint_actions[i][0] for i in row]),
                                             core._clusters_for_actions(row), core.ap_num) for row in chosen]
        joint_actions[:, t] = chosen
        env.step_compact(np.eye(9)[chosen[0]])
        estimate, actual = pairs.pop()
        digest.update(core.users_xy.tobytes())
        digest.update(actual.tobytes())
        # Optimistic individual upper bound: best five APs, full power at each,
        # perfect instantaneous MRT, no interference or backhaul sharing.
        best_gains = np.sort(np.sum(np.abs(actual)**2, axis=-1), axis=1)[:, -5:].sum(axis=1)
        upper[t] = radio.bandwidth * np.log2(1 + radio.power * best_gains / radio.noise) / 1e6
        for j, schedule in enumerate(schedules):
            beams = paper_beams(estimate, schedule, radio.power, radio.noise)
            sinr = downlink_links(actual, beams, radio.noise, 'power')[2]
            air[j, t] = radio.bandwidth * np.log2(1 + sinr) / 1e6
            served[j, t] = schedule.serving
        reference = core._last_physical_metrics
        np.testing.assert_allclose(air[0, t], reference['rate_pre']/1e6, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(feasible_rates(air[0, t], served[0, t], core.backhaul_caps/1e6, 1)[0],
                                   reference['rate']/1e6, rtol=1e-12, atol=1e-10)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, air=air, mask=np.packbits(served, axis=-1), actions=joint_actions, upper=upper,
                        cap_q=(core.backhaul_caps/1e6-50)/150, req_q=(core._rate_req_mbps-2)/18,
                        trace_sha256=digest.hexdigest())
    tmp.replace(path)
    env.close()


def replay(panel, workers):
    tasks = [(seed, v) for v in SPEEDS for seed in panel]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(sample, tasks):
            pass


def project(air, mask, capacity):
    offered = (air[..., None] * mask).sum(axis=2)
    ap_factor = np.minimum(1, np.divide(capacity, offered, out=np.ones_like(offered), where=offered>0))
    factor = np.where(mask, ap_factor[:, :, None, :], 1.).min(axis=3)
    rates = air * factor
    if np.any((rates[..., None] * mask).sum(axis=2) > capacity + 1e-8):
        raise AssertionError('Infeasible backhaul accounting')
    return rates, offered


def grid(panel, caps, qos, stage):
    rows = []
    for speed in SPEEDS:
        for seed in panel:
            with np.load(OUT / 'scenarios' / f's{seed}_v{speed}.npz') as case:
                air, upper = case['air'], case['upper']
                mask = np.unpackbits(case['mask'], axis=-1, count=30).astype(bool)
                for lo, hi in caps:
                    capacity = lo + (hi-lo)*case['cap_q']
                    rates, offered = project(air, mask, capacity)
                    total = rates.sum(axis=2)
                    for qlo, qhi in qos:
                        targets = qlo + (qhi-qlo)*case['req_q']
                        ratio = rates / targets
                        meets = (ratio >= 1).all(axis=2)
                        air_meets = (air >= targets).all(axis=2)
                        joint_possible = (upper >= targets).all(axis=1)
                        scored = np.where(meets, total, 0.)
                        row = dict(speed=speed, seed=seed, cap_lo=lo, cap_hi=hi, qos_lo=qlo, qos_hi=qhi,
                                   bound_feasible_steps=int(joint_possible.sum()))
                        for j, policy in enumerate(POLICIES):
                            rows.append(dict(**row, policy=policy, feasible_steps=int(meets[j].sum()),
                                full_trajectory=int(meets[j].all()), air_feasible_steps=int(air_meets[j].sum()),
                                ue_pass_fraction=float((ratio[j]>=1).mean()), min_service_ratio=float(ratio[j].min()),
                                mean_sum_mbps=float(total[j].mean()), air_sum_mbps=float(air[j].sum(axis=1).mean()),
                                max_shortfall_mbps=float(np.maximum(targets-rates[j],0).max()),
                                hard_goodput_mbps=float(scored[j].mean()),
                                ap_overload_fraction=float((offered[j]>capacity).mean())))
                        feasible_bank = meets.any(axis=0)
                        rows.append(dict(**row, policy='offline_menu', feasible_steps=int(feasible_bank.sum()),
                            full_trajectory=int(feasible_bank.all()), air_feasible_steps=int(air_meets.any(axis=0).sum()),
                            ue_pass_fraction=None, min_service_ratio=float(ratio.min(axis=2).max(axis=0).min()),
                            mean_sum_mbps=float(total.max(axis=0).mean()), air_sum_mbps=float(air.sum(axis=2).max(axis=0).mean()),
                            max_shortfall_mbps=float(np.maximum(targets-rates,0).max(axis=2).min(axis=0).max()),
                            hard_goodput_mbps=float(scored.max(axis=0).mean()), ap_overload_fraction=None))
    path = OUT / f'{stage}_scenario_grid.csv'
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row['cap_lo'], row['cap_hi'], row['qos_lo'], row['qos_hi'], row['speed'], row['policy'])
        groups.setdefault(key, []).append(row)
    stats = {}
    for key, group in groups.items():
        stats[key] = dict(policy=key[-1], trajectories=len(group), full_trajectories=sum(r['full_trajectory'] for r in group),
            feasible_steps=sum(r['feasible_steps'] for r in group), total_steps=HORIZON*len(group),
            feasible_step_fraction=np.mean([r['feasible_steps']/HORIZON for r in group]),
            air_full_trajectories=sum(r['air_feasible_steps']==HORIZON for r in group),
            air_feasible_steps=sum(r['air_feasible_steps'] for r in group),
            fronthaul_only_failed_steps=sum(r['air_feasible_steps']-r['feasible_steps'] for r in group),
            interference_free_upper_bound_steps=sum(r['bound_feasible_steps'] for r in group),
            worst_ratio=min(r['min_service_ratio'] for r in group),
            worst_shortfall_mbps=max(r['max_shortfall_mbps'] for r in group),
            hard_goodput_mbps=np.mean([r['hard_goodput_mbps'] for r in group]),
            sum_mbps=np.mean([r['mean_sum_mbps'] for r in group]), air_sum_mbps=np.mean([r['air_sum_mbps'] for r in group]),
            air_feasible_step_fraction=np.mean([r['air_feasible_steps']/HORIZON for r in group]))
    return stats


def policy_rank(s):
    return s['full_trajectories'], s['feasible_step_fraction'], s['hard_goodput_mbps']


def select(stats):
    candidates = []
    for caps in CAPS:
        for qos in QOS:
            winners = [max((stats[(*caps,*qos,v,p)] for p in POLICIES), key=policy_rank) for v in SPEEDS]
            minimum = min(w['full_trajectories'] for w in winners)
            min_steps = min(w['feasible_step_fraction'] for w in winners)
            min_margin = min(w['worst_ratio'] for w in winners)
            link_loss = np.mean([1 - w['sum_mbps']/w['air_sum_mbps'] for w in winners])
            mean_gap = np.mean([stats[(*caps,*qos,v,'offline_menu')]['hard_goodput_mbps'] -
                                w['hard_goodput_mbps'] for v, w in zip(SPEEDS,winners)])
            # For configurations passing all scenes require a 20% worst-UE margin
            # if possible. Prefer a meaningful 5-35% transport limitation, then
            # the highest QoS lower/upper bounds and larger causal-vs-menu gap.
            rank = (minimum, min_steps, min_margin >= 1.2, .05 <= link_loss <= .35, *qos, mean_gap)
            candidates.append((rank, caps, qos, [w['policy'] for w in winners]))
    _, caps, qos, winners = max(candidates)
    return dict(capacity_mbps=list(caps), target_mbps=list(qos), reference_by_speed=dict(zip(map(str,SPEEDS),winners)),
                radio=COMMON | dict(backhaul_lo=caps[0]*1e6, backhaul_hi=caps[1]*1e6,
                                    rate_req_lo_mbps=qos[0], rate_req_hi_mbps=qos[1]),
                status='development_candidate', screen=list(SCREEN), confirmation=list(CONFIRM))


def verify_config(path):
    """Run only evaluation, including the registered trajectory-level hard test."""
    config = json.loads(path.read_text(encoding='utf8'))
    if config['auto_retrain'] or config['training_enabled'] or config['evaluation']['steps'] != HORIZON:
        raise ValueError('Expected an evaluation-only 200-step hard-QoS configuration')
    rows = []
    for speed in config['evaluation']['speeds']:
        policy = config['causal_reference_by_speed'][str(speed)]
        for seed in config['evaluation']['development_scenarios']:
            env = make_env(seed, speed, **config['environment'])
            rates = []
            shortfalls = []
            fh_over = []
            for _ in range(HORIZON):
                decision = actions(env)[POLICIES.index(policy)]
                env.step_compact(np.eye(9)[decision])
                metrics = env.env._last_physical_metrics
                actual = metrics['rate']/1e6
                rates.append(actual.sum())
                shortfalls.append(max(0., float(np.max(env.env._rate_req_mbps-actual))))
                fh_over.append(max(0., float(np.max((actual @ metrics['served_by_ap']) -
                                       env.env.backhaul_caps/(1e6*env.env.paper_parameters.paper_xi)))))
            env.close()
            met = (np.asarray(shortfalls)==0.) & (np.asarray(fh_over)<=1e-8)
            rows.append(dict(speed=speed, seed=seed, policy=policy, steps=HORIZON, feasible_steps=int(met.sum()),
                             full_trajectory=bool(met.all()), max_shortfall_mbps=max(shortfalls),
                             max_capacity_excess_mbps=max(fh_over), sum_mbps=float(np.mean(rates))))
    write(OUT/'main_config_verification.json', rows)
    return rows


def report():
    selected = json.loads((OUT/'selected_config.json').read_text(encoding='utf8'))
    guard = (tuple(selected['capacity_mbps']), tuple(selected['target_mbps']))
    contrasts = {'screen_selected_low_target':guard, 'pressure_main':((150,300),(.1,.5)),
                 'original_paper':((50,200),(2,20)), 'original_targets_matched_capacity':((150,300),(2,20))}
    caps = sorted(set(g[0] for g in contrasts.values()))
    qos = sorted(set(g[1] for g in contrasts.values()))
    screen = summarize(grid(SCREEN,caps,qos,'contrast_screen'))
    confirmation = summarize(grid(CONFIRM,caps,qos,'contrast_confirmation'))
    evidence = {}
    for label, (cap, target) in contrasts.items():
        refs = {str(v): max((screen[(*cap,*target,v,p)] for p in POLICIES), key=policy_rank)['policy'] for v in SPEEDS}
        evidence[label] = dict(capacity_mbps=cap,qos_mbps=target,reference_by_speed=refs,
                              reason='original screen selection' if label=='screen_selected_low_target' else
                              'exploratory contrast examined after initial low-target confirmation')
        for name, stats in [('screen',screen),('confirmation',confirmation)]:
            evidence[label][name] = {str(v):{p:stats[(*cap,*target,v,p)] for p in (*POLICIES,'offline_menu')}
                                     for v in SPEEDS}
    write(OUT/'contrast_evidence.json',evidence)
    main = dict(protocol_id='paper-hard-qos-pressure-development-v1', scope='exploratory development only',
                training_enabled=False,auto_retrain=False,environment=COMMON | dict(
                backhaul_lo=150e6,backhaul_hi=300e6,rate_req_lo_mbps=.1,rate_req_hi_mbps=.5),
                objective=dict(maximize='mean delivered UE sum rate in Mbps on a feasible 100-second trajectory',
                    slot_feasible='all 30 delivered UE rates >= individual requirements AND every AP payload rate <= C_m/xi',
                    trajectory_feasible='all 200 slots feasible',qos_slack_mbps=0.,capacity_roundoff_mbps=1e-8,
                    infeasible='record failure and maximum deficit; sum rate is descriptive only',
                    native_paper_reward='unused; hard constraints are evaluated directly on delivered rates'),
                evaluation=dict(speeds=SPEEDS,steps=HORIZON,seconds=100,development_scenarios=CONFIRM),
                causal_reference_by_speed=evidence['pressure_main']['reference_by_speed'])
    path=OUT/'main_experiment.json'
    write(path,main)
    direct = verify_config(path)
    source = list(csv.DictReader((OUT/'contrast_confirmation_scenario_grid.csv').open(encoding='utf8')))
    for d in direct:
        recorded = next(r for r in source if r['policy']==d['policy'] and int(r['seed'])==d['seed']
                        and int(r['speed'])==d['speed'] and float(r['cap_lo'])==150 and float(r['qos_lo'])==.1)
        if int(recorded['feasible_steps'])!=d['feasible_steps'] or int(recorded['full_trajectory'])!=int(d['full_trajectory']):
            raise AssertionError('Direct native replay disagrees with projected-grid feasibility')
        np.testing.assert_allclose(d['sum_mbps'], float(recorded['mean_sum_mbps']),rtol=1e-11,atol=1e-8)
    write(OUT/'report_provenance.json',dict(script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        registration_sha256=sha256((OUT/'registration.json').read_bytes()).hexdigest(),
        direct_checks=len(direct),status='verified'))


def locked_validation(workers):
    config_path = ROOT/'configs/paper_mobile_hard_qos.json'
    config = json.loads(config_path.read_text(encoding='utf8'))
    refs = config['causal_reference_by_speed']
    if refs != {'0':'cb_with_weak_jt', '5':'NC', '15':'NC', '30':'JT_L4'}:
        raise ValueError('Causal references differ from the locked development choice')
    if [config['environment'][k] for k in ('backhaul_lo','backhaul_hi','rate_req_lo_mbps','rate_req_hi_mbps')] != [150e6,300e6,.1,.5]:
        raise ValueError('Locked operating point changed')
    methods = [Path(__file__), *[ROOT/p for p in ('envs/env_iicms_mobile.py','envs/env_core.py',
        'envs/paper_downlink.py','envs/physical_downlink.py','utils/channel_api.py')]]
    registration = dict(phase='locked development validation; not final blind test', seeds=list(LOCKED),
        speeds=list(SPEEDS), horizon=HORIZON, capacities_mbps=[[50,200],[150,300],[350,650]],
        qos_mbps=[.1,.5], primary_capacity_mbps=[150,300], policies=list(POLICIES),
        config_sha256=sha256(config_path.read_bytes()).hexdigest(), fixed_causal_reference=refs,
        retuning_permitted=False, training=False,
        source_sha256={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in methods})
    target = OUT/'locked_validation_registration.json'
    if target.exists():
        if json.loads(target.read_text(encoding='utf8'))!=registration:
            raise ValueError('The locked development registration has changed')
    else:
        if any((OUT/'scenarios'/f's{s}_v{v}.npz').exists() for s in LOCKED for v in SPEEDS):
            raise ValueError('New validation seed already sampled before registration')
        write(target,registration)
    print('Locked development validation registered, 20 new scenarios per speed', flush=True)
    replay(LOCKED,workers)
    caps = [tuple(pair) for pair in registration['capacities_mbps']]
    results = summarize(grid(LOCKED,caps,[(.1,.5)],'locked_validation'))
    witness_rows = []
    for v in SPEEDS:
        for seed in LOCKED:
            with np.load(OUT/'scenarios'/f's{seed}_v{v}.npz') as data:
                mask = np.unpackbits(data['mask'],axis=-1,count=30).astype(bool)
                air = data['air']
                q=.1 + .4*data['req_q']
                for lo,hi in caps:
                    r,offered = project(air,mask,lo+(hi-lo)*data['cap_q'])
                    total=r.sum(axis=2)
                    met=(r >= q).all(axis=2)
                    j=POLICIES.index(refs[str(v)])
                    restricted=met.any(axis=0)
                    # Select highest feasible sum rate; if none, maximize the minimum
                    # service ratio for diagnostics, never count that slot as feasible.
                    scores=np.where(met,total,-np.inf)
                    witness=np.where(restricted,scores.argmax(axis=0),(r/q).min(axis=2).argmax(axis=0))
                    t=np.arange(HORIZON)
                    best=total[witness,t]
                    common=met[j]
                    for label,actual,raw,feasible in [('causal',r[j],air[j],met[j]),
                            ('offline_menu_witness',r[witness,t],air[witness,t],restricted)]:
                        limited=(raw-actual)>1e-8
                        witness_rows.append(dict(speed=v,seed=seed,cap_lo=lo,cap_hi=hi,method=label,
                            feasible_steps=int(feasible.sum()),full=bool(feasible.all()),
                            ue_limited_fraction=float(limited.mean()),any_ue_limited_fraction=float(limited.any(axis=1).mean()),
                            sum_mbps=float(actual.sum(axis=1).mean()),air_mbps=float(raw.sum(axis=1).mean()),
                            lost_mbps=float((raw-actual).sum(axis=1).mean()),
                            common_feasible_steps=int(common.sum()),
                            common_feasible_sum_mbps_steps=float(actual[common].sum()),
                            feasible_sum_mbps_steps=float(actual[feasible].sum())))
    with (OUT/'locked_validation_cap_effects.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=witness_rows[0].keys())
        w.writeheader()
        w.writerows(witness_rows)
    summary={}
    for lo,hi in caps:
        by_speed={}
        for v in SPEEDS:
            item={}
            for cls,pol in [('causal',refs[str(v)]),('offline_menu','offline_menu')]:
                metrics=results[(lo,hi,.1,.5,v,pol)].copy()
                rows=[r for r in witness_rows if r['speed']==v and r['cap_lo']==lo and
                      r['method']==('causal' if cls=='causal' else 'offline_menu_witness')]
                for name in ('ue_limited_fraction','any_ue_limited_fraction','sum_mbps','air_mbps','lost_mbps'):
                    metrics['witness_'+name]=float(np.mean([r[name] for r in rows]))
                shared=sum(r['common_feasible_steps'] for r in rows)
                metrics['mean_sum_on_common_feasible_steps_mbps']=(sum(r['common_feasible_sum_mbps_steps'] for r in rows)/shared
                                                                  if shared else None)
                item[cls]=metrics
            by_speed[str(v)]=item
        summary[f'{lo}-{hi}']=by_speed
    if any(sha256(p.read_bytes()).hexdigest()!=registration['source_sha256'][p.relative_to(ROOT).as_posix()] for p in methods):
        raise RuntimeError('A registered source changed during validation')
    write(OUT/'locked_validation_summary.json',summary)
    print('Completed locked development validation',flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--report-only', action='store_true', help='Analyze existing paired scenarios and verify the native environment')
    p.add_argument('--verify-config', type=Path, help='Replay a registered JSON configuration; never starts training')
    p.add_argument('--locked-validation',action='store_true',help='Run fresh development panel with config and references fixed')
    args=p.parse_args()
    if args.locked_validation:
        locked_validation(args.workers)
        return
    if args.verify_config:
        result=verify_config(args.verify_config)
        print('Verified native rollout:',len(result),'trajectories,',sum(x['full_trajectory'] for x in result),'fully feasible')
        return
    if args.report_only:
        report()
        return
    sources = {name: sha256((ROOT/name).read_bytes()).hexdigest() for name in [
        'scripts/calibrate_hard_qos.py','envs/paper_downlink.py','envs/physical_downlink.py','envs/env_iicms_mobile.py',
        'envs/env_core.py','utils/channel_api.py']}
    registration = dict(sources=sources, config=COMMON, speeds=SPEEDS, sample_steps=HORIZON,
                        train=False, screen=SCREEN, confirmation=CONFIRM, capacities=CAPS, targets=QOS, policies=POLICIES)
    registry=OUT/'registration.json'
    if registry.exists() and json.loads(registry.read_text(encoding='utf8'))!=json.loads(json.dumps(registration)):
        raise ValueError('Existing raw replay has a different source registration. Use --report-only for archived scenarios.')
    write(registry, registration)
    replay(SCREEN, args.workers)
    screen = summarize(grid(SCREEN, CAPS, QOS, 'screen'))
    selected = select(screen)
    write(OUT/'selected_config.json', selected)
    print('Screen frozen', selected['capacity_mbps'], selected['target_mbps'], selected['reference_by_speed'], flush=True)
    replay(CONFIRM, args.workers)
    cap, qos = tuple(selected['capacity_mbps']), tuple(selected['target_mbps'])
    confirm = summarize(grid(CONFIRM, [cap], [qos], 'confirmation'))
    result = {}
    for label, stats in [('screen',screen),('confirmation',confirm)]:
        result[label] = {str(v): {p: stats[(*cap,*qos,v,p)] for p in (*POLICIES,'offline_menu')} for v in SPEEDS}
    write(OUT/'selected_evidence.json', result)
    for v in SPEEDS:
        print(v,result['confirmation'][str(v)][selected['reference_by_speed'][str(v)]],flush=True)
    report()


if __name__ == '__main__':
    main()
