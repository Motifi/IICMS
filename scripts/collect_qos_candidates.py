"""Collect independent scenario splits for one-step hard-QoS candidate evaluation."""
from argparse import ArgumentParser, Namespace
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from envs.physical_downlink import Schedule
from scripts.qos_candidate_radio import ap_weakest_ratio, intervention_targets, radio_label, weakest_margin

OUT = ROOT / 'analysis_outputs/qos_candidates'
CONFIG = ROOT / 'configs/paper_mobile_hard_qos.json'
SPLITS = dict(train=(511000,48), val=(512000,16), dev=(513000,20))
STEPS = tuple(range(4,200,10))
PAIR_ACTIONS = [('JT_L2','CB_L4'),('NC','JT_L2'),('JT_L2','JT_L2'),('NC','NC')]


def collect(task):
    split, index = task
    seed = SPLITS[split][0]+index
    env = IICMSMobileDiscreteActionEnv()
    settings = json.loads(CONFIG.read_text())['environment']
    env.configure(Namespace(**(settings | dict(ue_speed=15,seed=seed,num_aps=30))))
    history = env.reset().reshape(30,4,16)
    core = env.env
    radio = core._radio
    draw = radio.channel_pair
    def capture(*args):
        capture.pair = draw(*args)
        return capture.pair
    radio.channel_pair = capture
    names = core.action_names
    ref = names.index('CB_L5')
    base = np.full(30,ref)
    onehot = np.eye(len(names))[base]
    pairs = np.array([[names.index(a),names.index(b)] for a,b in PAIR_ACTIONS])
    rows = defaultdict(list)
    for t in range(200):
        probe = t in STEPS
        if probe:
            ue, pair, overlap = intervention_targets(history,core._rate_req_mbps,index,STEPS.index(t))
            rows['step'].append(t)
            rows['obs'].append(history.copy())
            rows['ue'].append(ue)
            rows['pair_ue'].append(pair)
            rows['pair_overlap'].append(overlap)
            rows['pair_actions'].append(pairs)
            joint = np.tile(base,(len(names)+len(pairs),1))
            joint[:len(names),ue]=np.arange(len(names))
            joint[len(names):,pair]=pairs
            schedules = [Schedule.from_clusters(np.asarray([core.joint_actions[i][0] for i in a]),
                                                core._clusters_for_actions(a),core.ap_num) for a in joint]
        history = env.step_compact(onehot)[0].reshape(30,4,16)
        if not probe:
            continue
        actual_reference = core._last_physical_metrics['rate']/1e6
        labels = [radio_label(*capture.pair,s,radio) for s in schedules]
        air, rates, offered = map(np.stack, zip(*labels))
        np.testing.assert_allclose(rates[ref],actual_reference,atol=1e-9,rtol=1e-12)
        np.testing.assert_allclose(air[ref],core._last_physical_metrics['rate_pre']/1e6,atol=1e-9,rtol=1e-12)
        serving = np.stack([s.serving for s in schedules])
        protect = np.stack([s.protect for s in schedules])
        ap_ratio = ap_weakest_ratio(air, serving,core._rate_req_mbps,core.backhaul_caps/1e6,radio.params.paper_xi)
        np.testing.assert_allclose(ap_ratio,(rates/core._rate_req_mbps).min(axis=1),rtol=1e-12,atol=1e-12)
        margin = weakest_margin(actual_reference,rates,core._rate_req_mbps)
        np.testing.assert_allclose(margin,(rates-core._rate_req_mbps).min(axis=1),atol=1e-10,rtol=1e-12)
        rows['base_rates_mbps'].append(actual_reference)
        rows['base_fail'].append(np.min(actual_reference-core._rate_req_mbps)<0)
        for prefix, part in [('single',slice(None,len(names))),('pair',slice(len(names),None))]:
            for k, v in [('serving',serving),('protect',protect),('ap_weakest_ratio',ap_ratio),('weakest_ue',(rates/core._rate_req_mbps).argmin(axis=1)),('rates_mbps',rates),('air_mbps',air),('ap_offered_mbps',offered),('margin_mbps',margin),
                         ('sum_mbps',rates.sum(axis=1)),('feasible',np.all(rates>=core._rate_req_mbps,axis=1)),
                         ('worst_ratio',np.min(rates/core._rate_req_mbps,axis=1))]:
                rows[prefix+'_'+k].append(v[part])
    env.close()
    path = OUT/split/f's{seed}.npz'
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **rows, action_names=np.array(names),req_mbps=core._rate_req_mbps,
                        cap_mbps=core.backhaul_caps/1e6,scenario=seed)
    tmp.replace(path)
    return split, int(np.sum(rows['base_fail']))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    for split in SPLITS:
        (OUT/split).mkdir(exist_ok=True,parents=True)
    meta = dict(splits=SPLITS, steps=STEPS, base='all CB_L5',pair_actions=PAIR_ACTIONS,
                scope='independent development scenario splits, fixed 15 m/s and 30 AP, 200 baseline steps per scene',
                feature_allowlist=['obs','req_mbps','cap_mbps','ue','pair_ue','pair_overlap','pair_actions','action_names','single_serving','single_protect','pair_serving','pair_protect'],
                obs='pre-step native paper reports [T,UE,4,16], oldest to latest; UE rate and AP load units 100 Mbps, distance km, ids one-based, missing zero',
                labels='all outcome arrays outside the feature allowlist are offline current-step labels; never input to prediction. AP weakest ratio is verified against min delivered/requirement for every intervention')
    (OUT/'protocol.json').write_text(json.dumps(meta,indent=2))
    tasks = [(split,i) for i in range(max(n for _,n in SPLITS.values())) for split,(_,n) in SPLITS.items() if i<n]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        totals=defaultdict(int)
        for split,count in pool.map(collect,tasks):
            totals[split]+=count
    print(dict(totals),flush=True)
if __name__=='__main__':
    main()
