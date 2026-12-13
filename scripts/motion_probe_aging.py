"""Freeze only pilot-to-data fast fading in a read-only, single-process replay."""
import argparse
from contextlib import contextmanager
import itertools
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import motion_probe as mp
from envs import physical_downlink as phy
import numpy as np


@contextmanager
def replay(radio):
    original, sample = phy.sparse_links, radio.fading.sample
    block_fading = []
    outcomes = []
    p = radio.parameters
    rate_factor = radio.bandwidth * radio.data_s * p.downlink_data_fraction

    def record(times):
        values = sample(times)
        if block_fading or len(times)!=2*radio.blocks:
            raise ValueError('Expected consecutive pilot samples, then data samples')
        np.testing.assert_allclose(times[radio.blocks:]-times[:radio.blocks], radio.data_s/2)
        block_fading.extend(zip(values[:radio.blocks].copy(), values[radio.blocks:].copy()))
        return values

    def evaluate(channel, beams, noise, combining, layout):
        actual = original(channel, beams, noise, combining, layout)
        pilot, tx = block_fading.pop(0)
        # For each UE-AP pair the consumed channel is tx multiplied by a
        # complex scalar sqrt(beta_tx)*exp(i*residual_phase), common to
        # its antennas. Retain that scalar, changing only the fast field.
        factor = np.sum(channel*tx.conj(), axis=2, keepdims=True) / np.sum(abs(tx)**2, axis=2, keepdims=True)
        matched = pilot * factor
        if not np.allclose(tx*factor, channel, atol=1e-16, rtol=1e-6):
            raise ValueError('Unaccounted channel component')
        alt = original(matched, beams, noise, combining, layout)
        available = radio.payload.ready_bits()
        y = np.minimum(available, rate_factor*p.spectral_efficiency(actual[2]))
        z = np.minimum(available, rate_factor*p.spectral_efficiency(alt[2]))
        jt = np.bincount(layout.ues, minlength=len(y)) > 1
        outcomes.append((y.sum(), z.sum(), (z-y)[jt].sum(), (z-y)[~jt].sum()))
        return actual

    with patch.object(radio.fading, 'sample', record), patch.object(phy, 'sparse_links', evaluate):
        yield outcomes


def rollout(dest, folder, seed, speed, name, steps, period):
    sim = mp.window(seed, speed, speed, steps)
    try:
        if sim.cfg != json.loads((folder/'config.json').read_text(encoding='utf8')):
            raise ValueError(f'Changed environment at {folder}')
        with np.load(folder/'trace.npz') as ref, replay(sim.c._radio) as outcomes:
            actions, rates = ref['actions'], ref['window_ue_mbps']
            if actions.shape != (steps//period, sim.c.agent_num) or actions.shape != rates.shape:
                raise ValueError(f'Incomplete archived windows at {folder}')
            for a, expected in zip(actions, rates):
                y = sim.advance(a, period)[0]
                np.testing.assert_allclose(y, expected, rtol=0, atol=1e-9)
            data = np.asarray(outcomes)
            if data.shape != (steps*sim.c._radio.blocks, 4) or not np.isfinite(data).all():
                raise ValueError('Invalid block replay')
            unit = sim.c.slot_dt * 1e6
            np.testing.assert_allclose(data[:, 0].reshape(len(rates), -1).sum(1)/(period*unit),
                                       rates.sum(1), rtol=0, atol=1e-9)
        if sim.scenario() != json.loads((folder/'run.json').read_text(encoding='utf8'))['scenario']:
            raise ValueError('Propagation scenario mismatch')
        np.savez_compressed(dest/f'{speed}-{name}-{seed}.npz', block_bits=data)
        actual, frozen, joint, local = data.sum(0)/(steps*unit)
        return dict(seed=seed, speed=speed, policy=name, scenario=sim.scenario(),
                    actual=actual, frozen=frozen, delta=frozen-actual, jt_delta=joint,
                    non_jt_delta=local, **dict(zip(mp.pc.PEAKS, sim.peaks)))
    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Study directory')
    parser.add_argument('--output', type=Path, default=Path('probe-aging/replay'),
                        help='New results directory relative to the study')
    parser.add_argument('--archive', type=Path, default=ROOT/'analysis_outputs/peer-speed-development-v1',
                        help='Original deterministic actor and greedy development trajectories')
    args = parser.parse_args()
    dest = (args.root/args.output).resolve()
    if args.root.resolve() not in dest.parents:
        parser.error('Output must be a new subdirectory of the study')
    plan = json.loads((args.archive/'config.json').read_text(encoding='utf8'))
    period, steps = plan['period'], plan['steps']
    if (plan['execution'] != 'deterministic' or plan['seeds'] != list(mp.pc.DEV)
            or plan['panel'] != 'main' or period != mp.PERIOD or steps <= 0 or steps % period
            or not set(mp.SPEEDS) <= set(plan['speeds']) or not set(mp.POLICIES) <= set(plan['policies'])):
        raise ValueError('Archive does not match the development protocol')
    tasks = [(args.archive/f'v{v}'/f'{name}-{period}'/str(seed), seed, v, name)
             for seed, v, name in itertools.product(mp.pc.DEV, mp.SPEEDS, mp.POLICIES)]

    def hashes():
        files = [args.archive/'config.json'] + [folder/k for folder, *_ in tasks
                                               for k in ('config.json', 'run.json', 'trace.npz')]
        return {p.relative_to(args.archive).as_posix(): mp.pc.digest(p) for p in files}

    src = Path(__file__).resolve()
    before = mp.sources() | {src.relative_to(ROOT).as_posix(): mp.pc.digest(src)}
    refs = hashes()
    dest.mkdir(parents=True, exist_ok=False)
    mp.pc.write(dest/'config.json', dict(protocol='peer-motion-aging-v1', steps=steps, period=period,
        seeds=mp.pc.DEV, speeds=mp.SPEEDS, policies=mp.POLICIES,
        execution='archived deterministic action replay', common=mp.pc.CONF['common'],
        archive=str(args.archive), reference_hashes=refs,
        intervention='Set midpoint fast fading to pilot-time value in read-only link evaluation',
        columns=['actual_bits','frozen_bits','delta_jt_bits','delta_non_jt_bits']))
    mp.pc.write(dest/'source_sha256.json', before)
    rows = [rollout(dest, *task, steps, period) for task in tasks]
    mp.csv_rows(dest/'raw.csv', rows)
    summary = []
    for v, name in itertools.product(mp.SPEEDS, mp.POLICIES):
        for seed in mp.pc.DEV:
            if len({r['scenario'] for r in rows if r['seed']==seed and r['speed']==v}) != 1:
                raise ValueError('Trajectory mismatch')
        values = [r for r in rows if r['speed']==v and r['policy']==name]
        summary.append(dict(speed=v, policy=name, **{k: np.mean([r[k] for r in values])
                            for k in ('actual','frozen','delta','jt_delta','non_jt_delta')}))
    if hashes() != refs or before != (mp.sources() | {src.relative_to(ROOT).as_posix():mp.pc.digest(src)}):
        raise ValueError('Replay source or reference changed')
    mp.csv_rows(dest/'means.csv', summary)
    mp.pc.write(dest/'complete.json', {p.name:mp.pc.digest(p) for p in dest.iterdir()})
    print(f'Verified {len(rows)} paired archived trajectories and wrote {dest}')


if __name__ == '__main__':
    main()
