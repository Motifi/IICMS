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


def radio_settings(profile):
    override = PLAN['sensitivity']['profiles'][profile]
    if not override.keys() <= PLAN['radio'].keys():
        raise ValueError('Unknown radio override')
    return PLAN['radio'] | override


def build(seed, speed, windows, profile='main'):
    steps = windows * PLAN['steps_per_window']
    cfg = settings(PLAN['panel'], seed, steps)
    cfg.update(radio_settings(profile))
    cfg.pop('fronthaul_buffer_s')  # Fixed bits override the legacy time-based buffer.
    cfg.update(ue_speed=float(speed), episode_seed=int(np.random.SeedSequence(
        [seed, 2]).generate_state(1)[0]))
    env = IICMSMobileDiscreteActionEnv()
    env.env.power_w = cfg['power_w']
    env.env.bandwidth_hz = cfg['bandwidth_hz']
    env.configure(argparse.Namespace(**cfg))
    env.seed(cfg['episode_seed'])
    env.reset()
    c = env.env
    r = c._radio
    if (c.physical_parameters.jt_combining != 'coherent' or not c.csi_aging or
            np.any(r.schedule.mode != 0) or r.blocks != 4 or
            r.power != cfg['power_w'] or r.bandwidth != cfg['bandwidth_hz'] or
            not np.isclose(r.block_s * 1000, cfg['radio_block_ms']) or
            not np.all(r.payload.capacity == cfg['fronthaul_buffer_mbit'] * 1e6) or
            r.capacity.min() < cfg['backhaul_lo'] or r.capacity.max() > cfg['backhaul_hi'] or
            any(getattr(r.parameters, k) != cfg[k] for k in asdict(r.parameters) if k in cfg)):
        raise ValueError('Expected causal coherent JT from the first block')
    return env, cfg


def experiment(seed, speed, name, windows, dest, profile='main'):
    started = time.monotonic()
    env, cfg = build(seed, speed, windows, profile)
    c = env.env
    radio = c._radio
    groups = geographical_groups(c.aps_xy, PLAN['groups'], PLAN['group_seed'])
    period = PLAN['steps_per_window']
    fingerprint = hashlib.sha256()
    for item in (c.aps_xy, c.users_xy, c.mu, c._waypoints, radio.fading.coefficients,
                 radio.fading.frequency):
        fingerprint.update(item.tobytes())
    shape = (windows, c.agent_num, c.ap_num)
    x = np.empty(shape, dtype=bool)
    gains = np.empty(shape)
    stamps = np.empty((windows, 2))
    rates = np.zeros(shape[:2])
    active = np.zeros_like(rates)
    applied = np.zeros(shape)
    flows = np.zeros((windows, len(FLOW)))
    ages = np.zeros((windows, 1 + int(np.ceil(radio.max_age / radio.block_s))), dtype=np.int64)
    inactive = np.zeros((windows, 3), dtype=np.int64)
    queue = np.zeros((windows, c.ap_num))
    busy = np.zeros_like(queue)
    old_count = 0
    first_age = (radio.ready_s + radio.burst_s/2) * 1000.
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
                lag = (m['csi_age_samples_ms'] - first_age) / (1000. * radio.block_s)
                bins = np.rint(lag).astype(int)
                if (np.any(np.abs(lag-bins) > 1e-7) or len(bins) + m['inactive_blocks'].sum()
                        != radio.blocks * c.agent_num):
                    raise RuntimeError('Unaccounted UE-block or inconsistent CSI age')
                ages[i] += np.bincount(bins, minlength=ages.shape[1])
                old_count += m['older_pilot_blocks']
                inactive[i] += m['inactive_blocks']
                queue[i] += m['fronthaul_queue_ratio'] / period
                dl = m['fronthaul_served_bits'] + m['fronthaul_dl_control_bits']
                busy[i] += (dl >= .9 * m['fronthaul_service_capacity_bits']) / period
        fingerprint.update(repr(radio.rng.bit_generator.state).encode())
        physical = asdict(c.physical_parameters)
    finally:
        env.close()
    rank = np.argsort(np.argsort(-gains, axis=2, kind='stable'), axis=2)
    nonprefix = ((rank >= x.sum(axis=2, keepdims=True)) & x).any(axis=2)
    changes = (x[1:] != x[:-1]).any(axis=2)
    if old_count != ages[:, 1:].sum() or not ages.sum():
        raise RuntimeError('Invalid CSI age accounting')
    age_grid = first_age + np.arange(ages.shape[1]) * radio.block_s * 1000
    row = dict(method=name, profile=profile, seed=seed, speed=speed, windows=windows,
               scenario=fingerprint.hexdigest(), seconds=windows * period * c.slot_dt,
               links=hashlib.sha256(c.backhaul_caps.tobytes()).hexdigest(),
               age_ms=float(np.average(age_grid, weights=ages.sum(axis=0))),
               older_fraction=float(old_count / ages.sum()), busy=float(busy.mean()),
               mean_buffer=float(queue.mean()), inactive_blocks=inactive.sum(axis=0).tolist(),
               mbps=float(rates.sum(axis=1).mean()), p05=float(np.percentile(rates.mean(axis=0), 5)),
               aps_per_ue=float(x.sum(axis=2).mean()), nonprefix=float(nonprefix.mean()),
               switch=float(changes.mean()), active=float(active.mean()), repairs=repairs,
               flow_mbps=dict(zip(FLOW, flows.mean(axis=0).tolist())),
               peaks=dict(zip(PEAKS, peaks.tolist())), affinity=affinity(),
               elapsed_s=time.monotonic() - started)
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / 'config.json', dict(protocol=PLAN['protocol'], profile=profile, method=name,
                                     settings=cfg, power_w=radio.power, bandwidth_hz=radio.bandwidth,
                                     noise_w=radio.noise, csi_deadline_ms=1000 * radio.ready_s,
                                     physical=physical, execution='deterministic'))
    np.savez_compressed(dest / 'trace.npz', requested=x, served_fraction=applied,
                        gain=gains, report_times=stamps, rate_mbps=rates, active=active,
                        flow_mbps=flows, groups=groups, aps=c.aps_xy, capacity=c.backhaul_caps,
                        age_histogram=ages, age_grid_ms=age_grid, inactive_blocks=inactive,
                        queue_ratio=queue, busy_fraction=busy)
    write(dest / 'run.json', row)
    return row


def hashes():
    return sources(SPEC, Path(__file__), ROOT / 'utils/association.py',
                   ROOT / 'utils/association_priority.py')


def run(out, jobs, smoke, sweep=False):
    panel = dict(PLAN)
    profiles = ['main']
    if sweep:
        spec = PLAN['sensitivity']
        panel.update({k: spec[k] for k in ('layouts', 'windows', 'methods')})
        profiles = list(spec['profiles'])
    if smoke:
        panel.update(layouts=[640299], speeds=[15], windows=4)
    tasks = [(seed, speed, method, p) for seed in panel['layouts'] for speed in panel['speeds']
             for method in panel['methods'] for p in profiles]
    out.mkdir(parents=True, exist_ok=False)
    original = hashes()
    write(out / 'source_sha256.json', original)
    write(out / 'config.json', dict(panel, smoke=smoke, sweep=sweep, jobs=jobs, numpy=np.__version__,
                                    execution='deterministic', affinity=affinity(), flow=FLOW))
    seen = {}
    links = {}
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(experiment, seed, speed, name, panel['windows'],
                               (out / p if sweep else out) / str(seed) / str(speed) / name, p)
                   for seed, speed, name, p in tasks]
        for f in as_completed(futures):
            row = f.result()
            key = row['seed'], row['speed']
            if seen.setdefault(key, row['scenario']) != row['scenario']:
                raise RuntimeError(f'Scenario mismatch for {key}')
            if links.setdefault((row['seed'], row['profile']), row['links']) != row['links']:
                raise RuntimeError('Unpaired capacities')
            if row['affinity'] != affinity():
                raise RuntimeError('Worker affinity changed')
            rows.append(row)
            print(f"{len(rows)}/{len(tasks)} {key} {row['profile']} {row['method']} "
                  f"{row['mbps']:.2f} Mbps, {row['aps_per_ue']:.2f} APs, {row['elapsed_s']:.2f} s", flush=True)
    if original != hashes():
        raise RuntimeError('Source changed during evaluation')
    write(out / 'runs.json', sorted(rows, key=lambda r: (r['profile'], r['seed'], r['speed'], r['method'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--sweep', action='store_true')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    suffix = ('-sweep' if args.sweep else '') + ('-smoke' if args.smoke else '')
    run(args.output or ROOT / 'analysis_outputs' / (PLAN['protocol'] + suffix),
        args.jobs, args.smoke, args.sweep)
