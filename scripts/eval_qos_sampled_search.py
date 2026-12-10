"""Evaluate a causal model-based local search on the QoS development panel."""
import argparse
from argparse import Namespace
import csv
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from envs.paper_torch import paper_radio_slots
from scripts.qos_candidate_radio import intervention_targets
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from scripts.collect_qos_candidates import OUT, CONFIG, PAIR_ACTIONS, SPLITS
from scripts.probe_paper_causal_channel_search import action_menu, draw_channels
from run_mobile_study import read, write


def best_fixed(training_summary):
    with training_summary.open(encoding='utf8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    from scripts.calibrate_hard_qos import FIXED
    fixed = [r for r in rows if r['method'] in FIXED]
    if {r['method'] for r in fixed} != set(FIXED):
        raise ValueError('The training panel must contain all nine fixed policies')
    return max(fixed, key=lambda r: (int(r['full']), int(r['feasible_slots']), float(r['sum_mbps'])))['method']


def choose(core, profiles, rng, draws, device):
    report = core._radio_report
    if report.ready_at > core._radio.time + 1e-9:
        raise RuntimeError('Unarrived report')
    estimate, channel = draw_channels(report, core.antennas_per_ap, draws, rng)
    users = np.arange(core.agent_num)
    schedules = [np.repeat(values[profiles, users], draws, axis=0) for values in action_menu(core)]
    radio = core._radio
    count = len(profiles)
    outputs = paper_radio_slots(
        np.tile(estimate,(count,1,1,1)),np.tile(channel,(count,1,1,1)),*schedules,
        np.tile(radio.capacity,(count*draws,1)),radio.power,radio.noise,radio.bandwidth,
        radio.params.paper_xi,device)
    rates = outputs[5].reshape(count,draws,-1)/1e6
    weakest = (rates / core._rate_req_mbps).min(axis=2)
    passes = (weakest >= 1).sum(axis=1)
    deficit = np.maximum(1-weakest,0).mean(axis=1)
    throughput = rates.sum(axis=2).mean(axis=1)
    return profiles[np.lexsort((-np.arange(count),throughput,-deficit,passes))[-1]]


def run(args):
    torch.set_num_threads(1)
    config = read(CONFIG)['environment']
    if args.anchor == 'train':
        anchor = best_fixed(OUT/'closed_loop/train'/f'ap{args.aps}'/'summary.csv')
    else:
        anchor = args.anchor
    output = OUT/'sampled_search'/f'ap{args.aps}_{anchor}_{args.draws}_{args.device}'
    write(output/'config.json', dict(aps=args.aps,anchor=anchor,draws=args.draws,device=args.device,
        split='dev',seeds=list(range(SPLITS['dev'][0],sum(SPLITS['dev']))),
        observation='arrived gain and rho2 plus reported UE rates, capacities and requirements',
        budget='9 single actions and 4 two-user edits; common simulated channel draws',
        ranking='max successful draws, min average normalized shortfall, max delivered rate'))
    rows=[]
    for index in range(SPLITS['dev'][1]):
        seed = SPLITS['dev'][0]+index
        env = IICMSMobileDiscreteActionEnv()
        env.configure(Namespace(**(config | dict(num_aps=args.aps,seed=seed,ue_speed=15))))
        obs=env.reset()
        core = env.env
        names=core.action_names
        anchor_id=names.index(anchor)
        base=np.full(core.agent_num,anchor_id)
        pair_actions=np.array([(names.index(a),names.index(b)) for a,b in PAIR_ACTIONS])
        encoding=np.eye(len(names))
        rng=np.random.default_rng([517302,seed])
        latencies=[]
        rates=[]
        margins=[]
        for step in range(200):
            start=perf_counter()
            frame=np.asarray(obs).reshape(core.agent_num,4,16)
            ue,pair,_=intervention_targets(frame,core._rate_req_mbps,index,(step//10+step%10-4)%60)
            profiles=np.tile(base,(len(names)+len(pair_actions),1))
            profiles[:len(names),ue]=np.arange(len(names))
            profiles[len(names):,pair]=pair_actions
            action=choose(core,profiles,rng,args.draws,args.device)
            latencies.append(1000*(perf_counter()-start))
            obs,_,_,_=env.step_compact(encoding[action])
            metrics=core._last_physical_metrics
            rate=metrics['rate']/1e6
            if (rate@metrics['served_by_ap']>core.backhaul_caps/1e6/core.paper_parameters.paper_xi+1e-8).any():
                raise RuntimeError('AP capacity exceeded')
            rates.append(rate.sum())
            margins.append((rate-core._rate_req_mbps).min())
        env.close()
        rows.append(dict(seed=seed,sum_mbps=np.mean(rates),feasible_slots=int((np.array(margins)>=0).sum()),
                         full=bool(min(margins)>=0),min_margin_mbps=min(margins),
                         p50_ms=np.median(latencies),p95_ms=np.percentile(latencies,95)))
    write(output/'scenarios.json',rows)
    print(output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aps',type=int,default=30)
    parser.add_argument('--draws',type=int,default=8)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--anchor',default='train')
    run(parser.parse_args())
