"""Frozen-block radio diagnostics on archived, deterministic peer development paths.

The recorded joint actions, exogenous channels, admitted streams, link traffic
and payload state follow the original run. Only the original beams drive it.
Every shadow calculation ends at the current block and has no policy meaning.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import peer_control as control
from envs import physical_downlink as phy
import numpy as np


ARCHIVE = ROOT / 'analysis_outputs/peer-speed-development-v1'
DEST = ROOT / 'analysis_outputs/peer-motion-v1/account'
SPEEDS = (3, 15, 30)
POLICIES = ('attention-827', 'greedy')
PERIOD, STEPS = 10, 500
ARMS = ('delivered', 'air', 'without_cb', 'inverse_L', 'jt_mrt')
GROUPS = ('jt', 'other')


def inverse_size(beams, serving):
    """Keep all directions. Divide the AP budget among users with weights 1/L."""
    weights = serving / serving.sum(1, keepdims=True).clip(min=1)
    sums = weights.sum(0)
    target = np.divide(weights, sums, out=np.zeros_like(weights), where=sums > 0)
    return beams * np.sqrt(target * serving.sum(0))[..., None]


def power_check(beams, serving, budget):
    powers = (np.abs(beams)**2).sum((0, 2))
    if not np.allclose(powers, budget * serving.any(0), rtol=0, atol=1e-6):
        raise ValueError('Unexpected shadow AP power')
    return powers.max()


@contextmanager
def collect(radio):
    """Read inputs to the native kernels. Only their original outputs are returned."""
    p = radio.parameters
    if not p.peer_equal_power or p.peer_csi != 'matrix' or not radio.aging:
        raise ValueError('Expected the peer equal-power protocol with CSI aging')
    factor = radio.bandwidth * radio.data_s * p.downlink_data_fraction
    native_beams, native_links = phy.downlink_beams, phy.sparse_links
    rows = []
    peak = 0.
    state = None

    def directions(local, error, serving, protection, joint, power, noise):
        nonlocal state
        state = local, error, serving, protection, joint, power, noise
        return native_beams(*state)

    def links(channel, beams, noise, combining, layout):
        nonlocal peak
        actual = native_links(channel, beams, noise, combining, layout)
        local, error, serving, protection, joint, power, _ = state
        jt = serving.sum(1) > 1
        if set(np.flatnonzero(jt)) != set(joint):
            raise RuntimeError('JT streams and CSI snapshots differ')
        ready = radio.payload.ready_bits()
        air = factor * p.spectral_efficiency(actual[2])
        delivered = np.minimum(ready, air)

        def shadow(w):
            nonlocal peak
            peak = max(peak, power_check(w, serving, power))
            sinr = native_links(channel, w, noise, combining, layout)[2]
            return np.minimum(ready, factor * p.spectral_efficiency(sinr))

        scale = np.sqrt(power / serving.sum(0).clip(min=1))[None, :, None]
        no_cb = delivered
        if protection.any():
            raw = native_beams(local, error, serving, np.zeros_like(protection), joint, power, noise)
            no_cb = shadow(phy.unit_vector(raw) * scale)
        # Per-AP MRT uses the same quantized, aged estimate as the original
        # JT solver. This arm changes no pilot, exchange, payload or stream.
        matched = beams.copy()
        if joint:
            users = np.fromiter(joint, dtype=int)
            estimates = np.stack([joint[u][0][u] for u in users])
            matched[users] = phy.unit_vector(estimates) * serving[users, :, None] * scale
        arms = (delivered, air, no_cb, shadow(inverse_size(beams, serving)), shadow(matched))
        by_group = [[bits[jt].sum(), bits[~jt].sum()] for bits in arms]
        rows.append((by_group, int(jt.sum()), int(serving.any(1).sum()),
                     int((air > ready + 1e-8).sum()), int((protection > 0).sum()), peak))
        return actual

    with patch.object(phy, 'downlink_beams', directions), patch.object(phy, 'sparse_links', links):
        yield rows


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def folder(speed, policy, seed):
    return ARCHIVE / f'v{speed}' / f'{policy}-{PERIOD}' / str(seed)


def task(args):
    out, speed, policy, seed = args
    path = folder(speed, policy, seed)
    run = read(path/'run.json')
    if (run['policy'], run['seed'], run['steps'], run['period']) != (policy, seed, STEPS, PERIOD):
        raise ValueError('Archived run mismatch')
    with np.load(path/'trace.npz') as data:
        actions, rates, loads = (data[k] for k in ('actions', 'window_ue_mbps', 'loads_mbps'))
    if actions.shape != (STEPS//PERIOD, 30):
        raise ValueError('Incomplete archived trace')
    with patch.dict(control.CONF['common'], ue_speed=float(speed)):
        sim = control.Window('main', seed, STEPS)
    try:
        if sim.cfg != read(path/'config.json'):
            raise ValueError('Archived settings mismatch')
        radio = sim.c._radio
        with collect(radio) as records:
            for idx, action in enumerate(actions):
                r, _, load = sim.advance(action, PERIOD)
                np.testing.assert_allclose(r, rates[idx], rtol=0, atol=1e-9)
                np.testing.assert_allclose(load, loads[idx], rtol=0, atol=1e-9)
        if sim.scenario() != run['scenario'] or len(records) != STEPS * radio.blocks:
            raise ValueError('Physical path mismatch')
        bits, n_jt, n_active, n_clipped, n_protect, peak = map(np.asarray, zip(*records))
        by_window = bits[:, 0].reshape(len(actions), -1).sum(1)/(PERIOD * radio.step_s * 1e6)
        np.testing.assert_allclose(by_window, rates.sum(1), rtol=0, atol=1e-9)
        np.savez_compressed(out/f'{speed}-{policy}-{seed}.npz', bits=bits, n_jt=n_jt,
                            n_active=n_active, n_clipped=n_clipped, n_protect=n_protect)
        row = dict(speed=speed, policy=policy, layout=seed, scenario=sim.scenario(),
                   blocks=len(records), shadow_peak_W=peak.max(), jt_per_block=n_jt.mean(),
                   tx_per_block=n_active.mean(), clipped_fraction=n_clipped.sum()/n_active.sum(),
                   protections_per_block=n_protect.mean())
        row.update(zip(control.PEAKS, sim.peaks))
        values = bits.sum(0)/(STEPS * radio.step_s * 1e6)
        for suffix, group in zip(('', '_jt', '_other'), (values.sum(1), *values.T)):
            y, air, off, inverse, mrt = group
            row.update({k+suffix: v for k,v in dict(mbps=y, air_gap=air-y, cb_net=y-off,
                        inverse_L_delta=inverse-y, joint_direction_net=y-mrt).items()})
        return row
    finally:
        sim.close()


def hashes(jobs):
    files = [ARCHIVE/'config.json', ARCHIVE/'source_sha256.json']
    for _, speed, policy, seed in jobs:
        files.extend(folder(speed, policy, seed)/name for name in ('config.json','trace.npz','run.json'))
    return control.sources(Path(__file__), *files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEST)
    parser.add_argument('--jobs', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    plan = read(ARCHIVE/'config.json')
    if (plan['protocol'], plan['execution'], plan['seeds'], plan['revision'][:7]) != (
            'peer-speed-development-v1', 'deterministic', list(control.DEV), 'e41175b'):
        raise ValueError('Unexpected archived development panel')
    jobs = [(args.root, v, p, s) for v in SPEEDS for s in control.DEV for p in POLICIES]
    before = hashes(jobs)
    args.root.mkdir(parents=True, exist_ok=False)
    control.write(args.root/'source_sha256.json', before)
    control.write(args.root/'config.json', dict(protocol='peer-block-account-v1',
                  execution='deterministic archived actions', source=plan['protocol'],
                  layouts=control.DEV, steps=STEPS, period=PERIOD, common=plan['common'],
                  policies=POLICIES, speeds=SPEEDS, bits_axes=['block','arm','group'],
                  arms=ARMS, groups=GROUPS, unit='Mbps', state='frozen each radio block'))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(task, jobs))
    if hashes(jobs) != before:
        raise RuntimeError('Input drift')
    if any(len({r['scenario'] for r in rows if r['layout']==s and r['speed']==v}) != 1
           for s in control.DEV for v in SPEEDS):
        raise RuntimeError('Unpaired scenarios')
    with (args.root/'layouts.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    keys = ['mbps', 'air_gap', 'cb_net', 'inverse_L_delta', 'joint_direction_net',
            'jt_per_block', 'tx_per_block', 'clipped_fraction', 'protections_per_block']
    summary = []
    for v in SPEEDS:
        for p in POLICIES:
            sample = [r for r in rows if r['speed']==v and r['policy']==p]
            result = {k:float(np.mean([r[k] for r in sample])) for k in rows[0]
                      if k in keys or k.endswith(('_jt', '_other'))}
            summary.append(dict(speed=v, policy=p, **result))
            print(v, p, {k:round(result[k], 3) for k in keys}, flush=True)
    control.write(args.root/'summary.json', summary)


if __name__ == '__main__':
    main()
