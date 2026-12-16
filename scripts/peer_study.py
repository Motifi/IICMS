"""Deterministic paired physical peer-CSI development baselines. No blind seeds."""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from utils.peer_baselines import choose_actions, SUPPORTED

SPEC = ROOT/'configs/peer_csi.json'
CONF = json.loads(SPEC.read_text())
DEFAULT = ROOT/'analysis_outputs'/CONF['protocol']


def source_hashes():
    paths = [SPEC, Path(__file__), ROOT/'utils/peer_baselines.py', ROOT/'utils/channel_api.py',
             *sorted((ROOT/'envs').glob('*.py'))]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def build(panel, seed, kind, steps):
    lo, hi = CONF['panels'][panel]
    cfg = dict(CONF['common'], seed=seed, backhaul_lo=lo*1e6, backhaul_hi=hi*1e6,
               peer_csi=kind, objective_horizon=steps)
    env = IICMSMobileDiscreteActionEnv()
    env.configure(argparse.Namespace(**cfg))
    env.seed(seed)
    env.reset()
    return env, cfg


def checked_step(env, action, eye, peaks):
    """Audit one physical step. Pass eye=None for an explicit UE-by-AP matrix."""
    c = env.env
    q = c._radio.payload
    original = q.deliver
    delivered = np.zeros(c.agent_num)
    copies = np.zeros(c.ap_num)
    def track(bits):
        actual = original(bits)
        delivered[:] += actual
        copies[:] += actual @ q.serving
        return actual
    q.deliver = track
    try:
        if eye is None:
            c.step_association(action)
        else:
            env.step_compact(eye[action])
    finally:
        del q.deliver
    m = c._last_physical_metrics
    cap = m['fronthaul_service_capacity_bits']
    dl = m['fronthaul_served_bits'] + m['fronthaul_dl_control_bits']
    ul = m['fronthaul_ul_control_bits']
    residual = (m['fronthaul_buffered_before_bits'] + m['fronthaul_arrival_bits']
                - m['fronthaul_current_drop_bits'] - m['fronthaul_queue_bits'] - copies)
    errors = max(np.abs(residual).max(), np.abs(copies-m['fronthaul_delivered_copies_bits']).max(),
                 np.abs(m['rate']*c.slot_dt - delivered).max())
    tests = np.array([m['max_ap_power'].max(),m['max_ap_streams'].max(), (dl/cap).max(),
                      (ul/m['fronthaul_ul_service_capacity_bits']).max(),errors])
    if not (np.isfinite(tests).all() and (m['rate']>=0).all()
            and (tests <= [c.power_w+1e-6,4,1.000001,1.000001,.001]).all()):
        raise RuntimeError(f'bad step {c._t}: {tests}')
    np.maximum(peaks, tests, out=peaks)
    return m


def rollout(task):
    panel, seed, name, kind, steps, root, sources = task
    dest = root/kind/panel/name/str(seed)
    if (dest/'run.json').exists():
        if (json.loads((dest/'source_sha256.json').read_text()) != sources or
                json.loads((dest/'config.json').read_text())['settings']['objective_horizon'] != steps):
            raise ValueError('Incompatible provenance, choose a fresh output directory')
        return json.loads((dest/'run.json').read_text())
    env, cfg = build(panel,seed,kind,steps)
    c = env.env
    dest.mkdir(parents=True,exist_ok=True)
    settings = dict(protocol=CONF['protocol'], policy=name, execution='deterministic',settings=cfg,
                    physical=asdict(c.physical_parameters), panel=panel)
    (dest/'config.json').write_text(json.dumps(settings,indent=2))
    (dest/'source_sha256.json').write_text(json.dumps(sources,indent=2))
    geo = hashlib.sha256(c.aps_xy.tobytes()+c._radio.fading.coefficients.tobytes()+c.backhaul_caps.tobytes())
    rates = np.empty((steps,c.agent_num))
    actions = np.empty_like(rates,dtype=np.int16)
    peaks = np.zeros(5)
    eye = np.eye(len(c.action_names))
    timers = np.zeros(3)
    started = time.monotonic()
    keys = ('fronthaul_served_bits','fronthaul_dl_control_bits','fronthaul_ul_control_bits',
            'fronthaul_csi_dl_bits','fronthaul_csi_ul_bits','fronthaul_current_drop_bits')
    totals = np.zeros(len(keys))
    busy = active = 0.
    for t in range(steps):
        actions[t] = choose_actions(c,name)
        m = checked_step(env, actions[t], eye, peaks)
        geo.update(c.users_xy.tobytes()+c.mu.tobytes())
        rates[t] = m['rate']/1e6
        totals += [m[k].sum() for k in keys]
        timers += [m['peer_cb_requests'],m['peer_cb_ready'],m['peer_cb_age_sum_ms']]
        dl = m['fronthaul_served_bits']+m['fronthaul_dl_control_bits']
        busy += np.mean(dl >= .9*m['fronthaul_service_capacity_bits'])
        active += m['cb_active_fraction'].mean()
    geo.update(repr(c._radio.rng.bit_generator.state).encode())
    loads = dict(zip(keys, (totals/(steps*c.slot_dt*1e6)).tolist()))
    result = dict(policy=name,kind=kind,panel=panel,seed=seed,steps=steps,seconds=steps*c.slot_dt,
                  scenario=geo.hexdigest(),sum_rate_mbps=float(rates.sum(1).mean()),
                  p05_ue_mbps=float(np.percentile(rates.mean(0),5)),loads_mbps=loads,
                  cb_requests=int(timers[0]),cb_ready=int(timers[1]),cb_active=active/steps,
                  cb_age_ms=timers[2]/max(1,timers[1]),dl_busy=busy/steps,
                  peaks=dict(zip(('power_w','streams','dl_ratio','ul_ratio','bit_error'),peaks.tolist())),
                  modes={a:float(np.mean(actions==i)) for i,a in enumerate(c.action_names)},
                  elapsed_s=time.monotonic()-started)
    np.savez_compressed(dest/'trace.npz',rate_mbps=rates,actions=actions,labels=c.action_names)
    env.close()
    tmp = dest/'run.tmp'
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(dest/'run.json')
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--methods',nargs='+',choices=SUPPORTED,default=SUPPORTED)
    p.add_argument('--panels',nargs='+',choices=CONF['panels'],default=list(CONF['panels']))
    p.add_argument('--kind',choices=('matrix','pilot','local'),default='matrix')
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--steps',type=int,default=CONF['common']['objective_horizon'])
    p.add_argument('--output',type=Path,default=DEFAULT)
    args=p.parse_args()
    sources=source_hashes()
    jobs=[(panel,s,n,args.kind,args.steps,args.output,sources)
          for n in args.methods for panel in args.panels for s in CONF['engineering_seeds']]
    seen={}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for item in as_completed([pool.submit(rollout,j) for j in jobs]):
            r=item.result()
            key=(r['panel'],r['seed'])
            if seen.setdefault(key,r['scenario']) != r['scenario']:
                raise RuntimeError('Paired scenario mismatch')
            print(r['panel'],r['seed'],r['policy'],round(r['sum_rate_mbps'],3),round(r['elapsed_s'],1),flush=True)
