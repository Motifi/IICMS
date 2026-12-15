"""Causal macro decisions for the peer-CSI downlink. One radio step is always 10 ms."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.peer_study import CONF, checked_step, choose_actions, source_hashes
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from utils.paper_observation import paper_frame, FEATURES
import numpy as np


PROTOCOL = 'peer-control-development-v1'
OUT = ROOT/'analysis_outputs'/PROTOCOL
NAMES = ['JT_L2','JT_L3','JT_L4','JT_L5','CB_L2','CB_L3','CB_L4','CB_L5','NC']
PEAKS = ('power_w', 'streams', 'dl_ratio', 'ul_ratio', 'bit_error')
DEV = tuple(CONF['engineering_seeds'])
PANELS = dict(dev=DEV, calibration=tuple(range(74440, 74448)), validation=tuple(range(74800, 74808)))
BASELINES = ('greedy', 'gap', 'rssi-dc', 'idle', 'local')


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources(*extra):
    files = [Path(__file__), ROOT/'utils/paper_observation.py', *extra]
    return source_hashes() | {p.relative_to(ROOT).as_posix():digest(p) for p in files}


def settings(panel, seed, steps, static=False):
    lo, hi = CONF['panels'][panel]
    return dict(CONF['common'], seed=seed, backhaul_lo=lo*1e6, backhaul_hi=hi*1e6,
                objective_horizon=steps, rate_req_lo_mbps=2., rate_req_hi_mbps=20.,
                reward_phi1=.5, reward_phi2=1., cluster_policy='static' if static else 'dynamic')


def original_obs(c):
    """Eq. 19 at report time. Count delivered stream copies, not prefetched data."""
    r = c._radio_report
    dist = c._pairwise_dist(r.xy, c.aps_xy)
    ap = r.metrics.get('fronthaul_delivered_copies_bits', np.zeros(c.ap_num))/c.slot_dt
    ue = r.metrics.get('rate', np.zeros(c.agent_num))
    return paper_frame(c._candidate_ap_order(), dist, ap, ue)[:, :FEATURES].copy()


def baseline(c, name, rssi=(1.,20.)):
    if name in ('greedy','gap'):
        return choose_actions(c, name)
    order = c._candidate_ap_order()
    if name == 'rssi-dc':
        if c.cluster_policy != 'dynamic':
            raise ValueError('RSSI-DC requires dynamic clustering')
        lo, hi = rssi
        if not 0 < lo <= hi:
            raise ValueError('Expected ordered positive RSSI thresholds')
        gain = c.decision_link_gain
        main = gain[np.arange(len(gain)),order[:,0]]
        ratio = main/np.maximum(gain.sum(1)-main, 1e-30)
        return np.where(ratio <= lo, 0, np.where(ratio <= hi, 4, 8))
    if name == 'idle':
        occupied = np.bincount(order[:,0], minlength=c.ap_num)
        return np.where(occupied[order[:,1]] == 0, 0, 4)
    if name == 'local':
        obs = original_obs(c)
        secondary, own = obs[:,7], obs[:,0]
        free = (secondary < .001) | (np.abs(secondary-own) < .001)
        return np.where(free & (own > 0), 0, 4)
    raise ValueError(name)


class Window:
    def __init__(self, panel, seed, steps, static=False, *, speed=None):
        self.cfg = settings(panel, seed, steps, static)
        if speed is not None:
            self.cfg['ue_speed'] = float(speed)
        self.env = IICMSMobileDiscreteActionEnv()
        self.env.configure(argparse.Namespace(**self.cfg))
        self.env.seed(seed)
        self.env.reset()
        self.c = c = self.env.env
        if list(c.action_names) != NAMES or c.agent_num != 30 or c.ap_num != 30:
            raise ValueError('This protocol expects the native nine actions and 30 APs/UEs')
        self.eye, self.peaks = np.eye(9), np.zeros(len(PEAKS))
        self.geo = hashlib.sha256(c.aps_xy.tobytes()+c._radio.fading.coefficients.tobytes()+c.backhaul_caps.tobytes())
        self.t = 0

    def advance(self, a, period):
        if period <= 0 or self.t + period > self.cfg['objective_horizon']:
            raise ValueError('Window would exceed trajectory')
        if a.shape != (30,) or a.min() < 0 or a.max() >= 9 or a.dtype.kind not in 'iu':
            raise ValueError('Invalid joint action')
        c = self.c
        rate = np.zeros(30)
        individual = np.zeros(30)
        loads = np.zeros(4)
        for _ in range(period):
            m = checked_step(self.env, a, self.eye, self.peaks)
            self.geo.update(c.users_xy.tobytes()+c.mu.tobytes())
            r = m['rate']/1e6
            rate += r
            # Mirrors physical reward_mode=paper, Eq. 21, including its offered-load convention.
            overload = m['offered_load'] * c.omega > c.backhaul_caps
            individual += (r >= c._rate_req_mbps)*(r.sum()-c.reward_phi1*r)
            individual -= c.reward_phi2*(c._radio.schedule.serving @ overload.astype(float))
            loads += [m[k].sum() for k in ('fronthaul_served_bits','fronthaul_dl_control_bits',
                                         'fronthaul_ul_control_bits','fronthaul_current_drop_bits')]
            self.t += 1
        return rate/period, individual/period, loads/(period*c.slot_dt*1e6)

    def scenario(self):
        h = self.geo.copy()
        h.update(repr(self.c._radio.rng.bit_generator.state).encode())
        return h.hexdigest()

    def close(self):
        self.env.close()


def evaluate(root, panel, seed, policy, period, steps, predict):
    if steps <= 0 or period < 1 or steps % period:
        raise ValueError('Use a positive integer number of complete windows')
    sim = Window(panel, seed, steps)
    try:
        rates, actions, loads = [], [], []
        for _ in range(steps//period):
            a = predict(sim.c)
            rate, _, load = sim.advance(a, period)
            rates.append(rate)
            actions.append(a.copy())
            loads.append(load)
        rates, actions = np.array(rates), np.array(actions)
        mode = np.array([0]*4+[1]*4+[2])[actions]
        result = dict(seed=seed, policy=policy, period=period, steps=steps, seconds=steps*sim.c.slot_dt,
                      scenario=sim.scenario(), sum_rate_mbps=float(rates.sum(1).mean()),
                      p05=float(np.percentile(rates.mean(0),5)),
                      change_fraction=float(np.sum(actions[1:]!=actions[:-1])/(30*max(steps-1,1))),
                      mode_share=dict(zip(('JT','CB','NC'),np.bincount(mode.ravel(),minlength=3)/mode.size)),
                      loads_mbps=dict(zip(('dl_data','dl_control','ul_control','discard'),np.mean(loads,0))),
                      peaks=dict(zip(PEAKS,sim.peaks.tolist())))
        dest = root/f'{policy}-{period}'/str(seed)
        dest.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(dest/'trace.npz', actions=actions, window_ue_mbps=rates, loads_mbps=loads)
        write(dest/'config.json', sim.cfg)
        write(dest/'run.json', result)
        return result
    finally:
        sim.close()


def summarize(rows, seeds):
    scenarios, groups = {}, {}
    for r in rows:
        key, s = f"{r['policy']}-{r['period']}",r['seed']
        if scenarios.setdefault(s,r['scenario']) != r['scenario']:
            raise ValueError('Mismatched propagation trajectories')
        group = groups.setdefault(key,{})
        if s in group:
            raise ValueError('Duplicate rollout')
        group[s] = r['sum_rate_mbps']
    if any(set(x)!=set(seeds) for x in groups.values()):
        raise ValueError('Incomplete evaluation')
    return {k:dict(mean_mbps=float(np.mean(list(v.values()))),by_seed=v) for k,v in groups.items()}


def reference_task(task):
    root,panel,seed,name,period,steps,rssi = task
    return evaluate(root,panel,seed,name,period,steps,lambda c:baseline(c,name,rssi))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',choices=CONF['panels'],default='main')
    parser.add_argument('--split',choices=PANELS,default='dev')
    parser.add_argument('--steps',type=int,default=10000)
    parser.add_argument('--policies',nargs='+',default=['greedy:5','greedy:10','rssi-dc:10'])
    parser.add_argument('--rssi',nargs=2,type=float,default=[1.,20.])
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--root',type=Path,required=True)
    args = parser.parse_args()
    seeds = PANELS[args.split]
    policies = [p.split(':') for p in args.policies]
    if any(name not in BASELINES or int(period)<1 or args.steps%int(period) for name,period in policies):
        parser.error('Use baseline_name:period and complete windows')
    args.root.mkdir(parents=True,exist_ok=False)
    before = sources()
    write(args.root/'source_sha256.json',before)
    write(args.root/'config.json',dict(protocol=PROTOCOL, panel=args.panel, split=args.split, seeds=seeds,
          policies=policies, rssi=args.rssi, steps=args.steps, execution='deterministic'))
    tasks = [(args.root,args.panel,s,n,int(p),args.steps,args.rssi) for n,p in policies for s in seeds]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(reference_task,tasks))
    if sources()!=before:
        raise ValueError('Source changed')
    summary = summarize(rows,seeds)
    write(args.root/'summary.json',summary)
    print(summary)


if __name__ == '__main__':
    main()
