"""Paired development experiment for explicit coherent-JT serving sets."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

from scripts.peer_control import ROOT, PEAKS, settings, sources, write
from scripts.peer_study import checked_step
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from utils.association import capa, cover_unserved, fairdiff, geographical_groups, hybrid_ua, strongest
from utils.association_priority import restricted
import numpy as np


SPEC = ROOT / 'configs/association.json'
PLAN = json.loads(SPEC.read_text())
FLOW = ('fronthaul_served_bits', 'fronthaul_dl_control_bits', 'fronthaul_ul_control_bits',
        'fronthaul_csi_dl_bits', 'fronthaul_csi_ul_bits', 'fronthaul_delivered_copies_bits')


def affinity():
    if os.name == 'nt':
        import ctypes
        mask, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not ctypes.windll.kernel32.GetProcessAffinityMask(
                ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system)):
            raise OSError('Cannot verify CPU affinity')
        return mask.value
    if hasattr(os, 'sched_getaffinity'):
        return sum(1 << cpu for cpu in os.sched_getaffinity(0))
    return None


def select(name, gain, groups, capacity, last_gain=None, last=None):
    """Consume only arrived gains, deployment labels and previous requests."""
    repair_count = 0
    if name in ('top1', 'top2', 'top3', 'fairdiff-top2'):
        x = strongest(gain, int(name[-1]))
    elif name in ('restricted2', 'restricted4'):
        x = restricted(gain, int(name[-1]))
    elif name in ('capa97', 'capa80'):
        x = capa(gain, capacity, theta=int(name[-2:]) / 100)
        repair_count = int((~x.any(axis=1)).sum())
        if repair_count:
            x = cover_unserved(x, gain, capacity)
        if x.sum(axis=0).max() > capacity:
            raise RuntimeError('CAPA exceeded its AP association limit')
    elif name in ('hybrid', 'hybrid-size', 'fairdiff-hybrid'):
        x = hybrid_ua(gain, groups)
        if name == 'hybrid-size':
            # Control for cardinality, keeping each UE's requested number of copies.
            rank = np.argsort(np.argsort(-gain, axis=1, kind='stable'), axis=1)
            x = rank < x.sum(axis=1, keepdims=True)
    else:
        raise ValueError(name)
    if name.startswith('fairdiff-') and last is not None:
        x = fairdiff(gain, x, last_gain, last)
    return x, repair_count


def build(seed, speed, windows):
    steps = windows * PLAN['steps_per_window']
    cfg = settings(PLAN['panel'], seed, steps)
    cfg.update(ue_speed=float(speed), initial_singleton_jt=True, csi_precoder='stale')
    env = IICMSMobileDiscreteActionEnv()
    env.configure(argparse.Namespace(**cfg))
    env.seed(seed)
    env.reset()
    c = env.env
    if (c.physical_parameters.jt_combining != 'coherent' or not c.csi_aging or
            np.any(c._radio.schedule.mode != 0) or c._radio.blocks != 4):
        raise ValueError('Expected causal coherent JT from the first block')
    return env, cfg


def experiment(seed, speed, name, windows, dest):
    started = time.monotonic()
    env, cfg = build(seed, speed, windows)
    c = env.env
    radio = c._radio
    groups = geographical_groups(c.aps_xy, PLAN['groups'], PLAN['group_seed'])
    period = PLAN['steps_per_window']
    fingerprint = hashlib.sha256()
    for item in (c.aps_xy, c.backhaul_caps, c.users_xy, c.mu, radio.fading.coefficients):
        fingerprint.update(item.tobytes())
    shape = (windows, c.agent_num, c.ap_num)
    x = np.empty(shape, dtype=bool)
    gains = np.empty(shape)
    stamps = np.empty((windows, 2))
    rates = np.zeros(shape[:2])
    active = np.zeros_like(rates)
    applied = np.zeros(shape)
    flows = np.zeros((windows, len(FLOW)))
    peaks = np.zeros(len(PEAKS))
    repairs = 0
    try:
        for i in range(windows):
            report = c._radio_report
            if not report.measured_at <= report.ready_at <= radio.time + 1e-12:
                raise RuntimeError('Observation unavailable')
            gains[i] = report.gain
            stamps[i] = report.measured_at, report.ready_at
            x[i], n = select(name, gains[i], groups, c.physical_parameters.pilot_symbols,
                             gains[i - 1] if i else None, x[i - 1] if i else None)
            repairs += n
            for _ in range(period):
                m = checked_step(env, x[i], None, peaks)
                if m['peer_cb_requests'] or np.any(m['applied_mode_shares'][:, 1:]):
                    raise RuntimeError('Unexpected coordination mode')
                fingerprint.update(c.users_xy.tobytes())
                fingerprint.update(c.mu.tobytes())
                rates[i] += m['rate'] / (period * 1e6)
                active[i] += m['transmitting_mode_shares'][:, 0] / period
                applied[i] += m['serving_fraction'] / period
                flows[i] += np.array([m[key].sum() for key in FLOW]) / (period * c.slot_dt * 1e6)
        fingerprint.update(repr(radio.rng.bit_generator.state).encode())
        physical = asdict(c.physical_parameters)
    finally:
        env.close()
    rank = np.argsort(np.argsort(-gains, axis=2, kind='stable'), axis=2)
    nonprefix = ((rank >= x.sum(axis=2, keepdims=True)) & x).any(axis=2)
    changes = (x[1:] != x[:-1]).any(axis=2)
    row = dict(method=name, seed=seed, speed=speed, windows=windows,
               scenario=fingerprint.hexdigest(), seconds=windows * period * c.slot_dt,
               mbps=float(rates.sum(axis=1).mean()), p05=float(np.percentile(rates.mean(axis=0), 5)),
               aps_per_ue=float(x.sum(axis=2).mean()), nonprefix=float(nonprefix.mean()),
               switch=float(changes.mean()), active=float(active.mean()), repairs=repairs,
               flow_mbps=dict(zip(FLOW, flows.mean(axis=0).tolist())),
               peaks=dict(zip(PEAKS, peaks.tolist())), affinity=affinity(),
               elapsed_s=time.monotonic() - started)
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / 'config.json', dict(protocol=PLAN['protocol'], method=name, settings=cfg,
                                     physical=physical, execution='deterministic'))
    np.savez_compressed(dest / 'trace.npz', requested=x, served_fraction=applied,
                        gain=gains, report_times=stamps, rate_mbps=rates, active=active,
                        flow_mbps=flows, groups=groups, aps=c.aps_xy, capacity=c.backhaul_caps)
    write(dest / 'run.json', row)
    return row


def hashes():
    return sources(SPEC, Path(__file__), ROOT / 'utils/association.py',
                   ROOT / 'utils/association_priority.py')


def run(out, jobs, smoke):
    panel = dict(PLAN)
    if smoke:
        panel.update(layouts=[640299], speeds=[15], windows=4)
    tasks = [(seed, speed, method) for seed in panel['layouts'] for speed in panel['speeds']
             for method in panel['methods']]
    out.mkdir(parents=True, exist_ok=False)
    original = hashes()
    write(out / 'source_sha256.json', original)
    write(out / 'config.json', dict(panel, smoke=smoke, jobs=jobs, numpy=np.__version__,
                                    execution='deterministic', affinity=affinity(), flow=FLOW))
    seen = {}
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(experiment, seed, speed, name, panel['windows'],
                               out / str(seed) / str(speed) / name) for seed, speed, name in tasks]
        for f in as_completed(futures):
            row = f.result()
            key = row['seed'], row['speed']
            if seen.setdefault(key, row['scenario']) != row['scenario']:
                raise RuntimeError(f'Scenario mismatch for {key}')
            if row['affinity'] != affinity():
                raise RuntimeError('Worker affinity changed')
            rows.append(row)
            print(f"{len(rows)}/{len(tasks)} {key} {row['method']} "
                  f"{row['mbps']:.2f} Mbps, {row['aps_per_ue']:.2f} APs, {row['elapsed_s']:.2f} s", flush=True)
    if original != hashes():
        raise RuntimeError('Source changed during evaluation')
    write(out / 'runs.json', sorted(rows, key=lambda r: (r['seed'], r['speed'], r['method'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'analysis_outputs' / PLAN['protocol'])
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.output, args.jobs, args.smoke)
