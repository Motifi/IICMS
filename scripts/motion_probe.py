"""Offline paired diagnostics on the four peer development layouts only.

The live simulator is unchanged. Read-only beam probes never feed an action,
rate, CSI sample or queue update back to the policy or physical trajectory.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import copy, deepcopy
import csv
from functools import lru_cache
import hashlib
import itertools
from math import comb
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import peer_control as pc
from scripts.peer_features import FEATURES, tokens
from envs import physical_downlink as phy
import numpy as np

WEIGHTS = pc.OUT / 'credit-827' / 'attention' / 'final.pt'
MODEL_HASH = '4470788f2f0a2b9e394a0cef29923e8cbf88c0340d9d70667ddf2f3181847dbb'
CREDIT = pc.OUT / 'credit-v2' / 'features.pt'
CREDIT_HASH = 'fb3f34e62402d9e7fe56723a0ad0fab73328f894d0fc2ec2636f466c29e10e93'
POLICIES = ('attention-827', 'greedy')
MODES = (8, 4, 0, 1)
ENDS = (3, 30)
PERIOD = 10
SPEEDS = (3, 15, 30)
GROUPS = dict(streams=(11,), queue=(12,13,14,15), interference=(19,), own_rate=(23,),
              schedule=(16,17,18,20,21,22,24,25))


def csv_rows(path, rows):
    with path.open('w', newline='', encoding='utf8') as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def sources():
    extras = [ROOT/'scripts'/f'peer_{s}.py' for s in ('features','tokens','light','models','credit')]
    return pc.sources(Path(__file__), *extras)


@lru_cache(maxsize=1)
def actor():
    import torch
    from scripts.peer_models import make_actor
    torch.set_num_threads(1)
    if pc.digest(WEIGHTS) != MODEL_HASH:
        raise ValueError('Unrecognized reference checkpoint')
    model = make_actor('attention')
    checkpoint = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['actor'])
    return model.eval()


def predict(x):
    import torch
    with torch.inference_mode():
        return actor()(torch.from_numpy(x)).argmax(-1).numpy()


def window(seed, geometry, doppler, steps):
    """Scale the same sinusoid frequencies for generation AND prediction."""
    if min(geometry, doppler) <= 0:
        raise ValueError('Positive speeds required')
    with patch.dict(pc.CONF['common'], ue_speed=float(geometry)):
        sim = pc.Window('main', seed, steps)
    radio = sim.c._radio
    if not radio.aging or radio.time or radio.parameters.csi_precoder != 'predict':
        raise ValueError('Expected fresh physical CSI with prediction enabled')
    f = radio.fading
    if geometry != doppler:
        f.frequency *= doppler / geometry
        f.doppler *= doppler / geometry
    np.testing.assert_allclose(f.doppler, doppler * 1.9e9 / 299792458)
    return sim


def initial(sim):
    h = sim.geo.copy()
    c = sim.c
    for x in (c.users_xy, c.mu, c._waypoints, c._rate_req_mbps,
              (c._radio.fading.frequency / c._radio.fading.doppler[:, None]).round(10)):
        h.update(x.tobytes())
    return h.hexdigest()


@contextmanager
def instrument(sim):
    """Record queue events and instantaneous, fixed-geometry beam interventions."""
    radio = sim.c._radio
    q = radio.payload
    orig_config, orig_beams, orig_links = q.reconfigure, phy.downlink_beams, phy.sparse_links
    totals = Counter()
    p = radio.parameters
    scale = radio.bandwidth * radio.data_s * p.downlink_data_fraction
    joint = mask = mrt = None

    def configure(serving):
        invalid = ((q.pending + q.at_radio) * (q.serving & ~serving)).sum()
        before = q.discarded.sum()
        replay = orig_config(serving)
        totals['invalidated'] += invalid
        totals['other_reconfiguration'] += q.discarded.sum() - before - invalid
        totals['replay_requested'] += replay.sum()
        return replay

    def beams(local, error, serving, protection, reports, power, noise):
        nonlocal mask, joint, mrt
        joint = np.zeros(len(serving), bool)
        joint[list(reports)] = True
        mask = serving
        # Only non-JT directions depend on protection. Retain the original
        # power and all JT precoders. No change to CSI/control traffic.
        # Both the SLNR stage and the final equal-power stage normalize.
        mrt = phy.unit_vector(phy.unit_vector(local)) if protection.any() else None
        return orig_beams(local, error, serving, protection, reports, power, noise)

    def links(channel, w, noise, combining, layout):
        actual = orig_links(channel, w, noise, combining, layout)
        available = q.ready_bits()

        def bits(sinr):
            return np.minimum(scale * p.spectral_efficiency(sinr), available)

        def alternative_weights(weights):
            return bits(orig_links(channel, weights, noise, combining, layout)[2])

        y = bits(actual[2])
        if mrt is not None:
            unprotected = w.copy()
            powers = np.sqrt(radio.power / mask.sum(0).clip(min=1))
            local = mask & ~joint[:, None]
            unprotected[local] = (mrt * powers[None, :, None])[local]
            totals['protection_net'] += (y - alternative_weights(unprotected)).sum()
        if joint.any():
            # Silence JT beams, then split the freed power among remaining
            # local beams. Only measure effects on those surviving flows.
            muted = w.copy()
            muted[joint] = 0
            quiet = alternative_weights(muted)
            totals['jt_delivery'] += y[joint].sum()
            totals['jt_interference_relief'] += (quiet - y)[~joint].sum()
            ratio = mask.sum(0) / mask[~joint].sum(0).clip(min=1)
            relaxed = alternative_weights(muted * np.sqrt(ratio)[None, :, None])
            totals['jt_power_recovery'] += (relaxed - quiet)[~joint].sum()
        return actual

    with patch.object(q, 'reconfigure', configure), patch.object(phy, 'downlink_beams', beams), \
            patch.object(phy, 'sparse_links', links):
        yield totals


def cell(task):
    dest, seed, g, d, name, steps = task
    sim = window(seed, g, d, steps)
    c = sim.c
    row = dict(seed=seed, geometry=g, doppler=d, policy=name, initial=initial(sim))
    stats = Counter()
    previous = order = None
    actions, observations, rates = [], [], []
    try:
        with instrument(sim) as events:
            for t in range(steps):
                new_order = c._candidate_ap_order()
                if t % PERIOD == 0:
                    if name == 'greedy':
                        a = pc.baseline(c, name)
                    else:
                        observations.append(tokens(c))
                        a = predict(observations[-1][None])[0]
                    actions.append(a)
                r, _, load = sim.advance(a, 1)
                rates.append(r)
                m = c._last_physical_metrics
                serving = c._radio.schedule.serving
                if t:
                    stats['serving_change'] += (serving != previous).any(1).mean()
                    stats['top1_change'] += (new_order[:, 0] != order[:, 0]).mean()
                    stats['top5_change'] += (new_order != order).any(1).mean()
                previous, order = serving.copy(), new_order.copy()
                ages = m['csi_age_samples_ms']
                stats.update(dict(zip(('payload','dl_control','ul_control','discard'), load)))
                stats.update(air=m['rate_pre'].sum()/1e6, csi_age_sum=ages.sum(), samples=len(ages),
                             cb_requests=m['peer_cb_requests'], cb_ready=m['peer_cb_ready'],
                             cb_active=m['cb_active_fraction'].mean(),
                             pending_ms=m['fronthaul_queue_delay_ms'].mean(),
                             queue_ratio=m['fronthaul_queue_ratio'].mean(),
                             streams=m['ap_streams'].mean(),
                             rho2_active=(m['rho2']*m['transmitting_mode_shares'].sum(1)).sum(),
                             tx=m['transmitting_mode_shares'].sum())
        row.update(scenario=sim.scenario(), rng=hashlib.sha256(
            repr(c._radio.rng.bit_generator.state).encode()).hexdigest())
        actions, rates = np.asarray(actions), np.asarray(rates)
        row.update(mbps=rates.sum(1).mean(), jt=(actions<4).mean(), cb=((actions>=4)&(actions<8)).mean(),
                   nc=(actions==8).mean(), switch=(actions[1:]!=actions[:-1]).mean(),
                   age_ms=stats['csi_age_sum']/stats['samples'], rho2=stats['rho2_active']/stats['tx'],
                   cb_readiness=stats['cb_ready']/max(stats['cb_requests'], 1))
        for key in ('payload','dl_control','ul_control','discard','air','cb_active','pending_ms',
                    'queue_ratio','streams'):
            row[key] = stats[key]/steps
        for key in ('serving_change','top1_change','top5_change'):
            row[key] = stats[key]/(steps-1)
        for key in ('invalidated','other_reconfiguration','replay_requested','protection_net',
                    'jt_delivery','jt_interference_relief','jt_power_recovery'):
            row[key] = events[key]/(steps*c.slot_dt*1e6)
        row['new_rejection'] = row['discard']-row['invalidated']-row['other_reconfiguration']
        row['air_unfilled'] = row['air']-row['mbps']
        if min(row['new_rejection'], row['air_unfilled']) < -1e-6:
            raise ValueError('Invalid queue attribution')
        if g == d and steps <= 500:
            path = ROOT/f'analysis_outputs/peer-speed-development-v1/v{g}/{name}-10/{seed}/trace.npz'
            with np.load(path) as reference:
                np.testing.assert_array_equal(actions, reference['actions'][:len(actions)])
                np.testing.assert_allclose(rates.reshape(-1, PERIOD, 30).mean(1),
                                           reference['window_ue_mbps'][:len(actions)], rtol=0, atol=1e-9)
        np.savez_compressed(dest/f'{seed}-{g}-{d}-{name}.npz', actions=actions, rates=rates,
                            observations=np.asarray(observations))
        row.update({f'peak_{k}': v for k, v in zip(pc.PEAKS, sim.peaks)})
        return row
    finally:
        sim.close()


def run_grid(dest, pool, steps):
    jobs = itertools.product(pc.DEV, ENDS, ENDS, POLICIES)
    rows = list(pool.map(cell, [(dest, *args, steps) for args in jobs]))
    for seed in pc.DEV:
        own = [r for r in rows if r['seed']==seed]
        if len({(r['initial'], r['rng']) for r in own}) != 1:
            raise ValueError('Unpaired random realizations')
        for g in ENDS:
            if len({r['scenario'] for r in own if r['geometry']==g}) != 1:
                raise ValueError('Doppler intervention disturbed geometry')
    csv_rows(dest/'grid.csv', rows)
    summary = []
    for g, d, name in itertools.product(ENDS, ENDS, POLICIES):
        group = [r for r in rows if (r['geometry'],r['doppler'],r['policy'])==(g,d,name)]
        means = {k: np.mean([r[k] for r in group]) for k in list(group[0])[7:]}
        summary.append(dict(geometry=g, doppler=d, policy=name, **means))
        print(g, d, name, round(means['mbps'], 3), round(means['jt'], 4), flush=True)
    csv_rows(dest/'means.csv', summary)
    attribution = list(pool.map(swap_features, itertools.product((dest,),pc.DEV,ENDS)))
    csv_rows(dest/'attribution.csv', attribution)


def shapley(values, n):
    """Exact contributions of all groups for a low-to-high paired feature swap."""
    if len(values) != 2**n:
        raise ValueError('Missing feature combinations')
    result = []
    for k in range(n):
        bit = 1 << k
        result.append(sum((values[i|bit]-values[i]) / (n*comb(n-1,i.bit_count()))
                          for i in range(2**n) if not i & bit))
    np.testing.assert_allclose(sum(result), values[-1] - values[0], atol=1e-12)
    return result


def swap_features(task):
    """Analyze model response, not the physical performance of a hybrid state."""
    dest, seed, g = task
    xs, js = [], []
    for d in ENDS:
        with np.load(dest/f'{seed}-{g}-{d}-attention-827.npz') as rec:
            xs.append(rec['observations'])
            js.append((rec['actions']<4).mean())
    np.testing.assert_array_equal(xs[0][...,:11], xs[1][...,:11])
    values = []
    for mask in range(2**len(GROUPS)):
        hybrid = xs[0].copy()
        for bit, group in enumerate(GROUPS.values()):
            if mask & (1 << bit):
                hybrid[...,group] = xs[1][...,group]
        values.append((predict(hybrid)<4).mean())
    np.testing.assert_allclose([values[0], values[-1]], js, atol=0, rtol=0)
    contributions = shapley(values, len(GROUPS))
    return dict(seed=seed, geometry=g, jt_low=js[0], jt_high=js[1],
                **dict(zip(GROUPS, contributions)))


def focal_pairs(seed, steps, n):
    """Random time without replacement, one distinct user each. Skip reset and final window."""
    rng = np.random.default_rng([seed, 5917])
    times = rng.choice(np.arange(1, steps//PERIOD-1), n, replace=False)
    users = rng.permutation(30)[:n]
    return dict(sorted(zip(times.tolist(), users.tolist())))


def clone(sim):
    twin = copy(sim)
    twin.geo = sim.geo.copy()
    twin.env = deepcopy(sim.env)
    twin.c = twin.env.env
    twin.peaks = sim.peaks.copy()
    return twin


def branch(sim, u, action, joint, recovery):
    """Replace one request in the first 100 ms only, then replay all 30 reference requests."""
    twin = clone(sim)
    try:
        a = joint.copy()
        a[u] = action
        r1, _, l1 = twin.advance(a, PERIOD)
        r2, _, l2 = twin.advance(recovery, PERIOD)
        return np.stack([r1, (r1+r2)/2]), np.stack([l1, (l1+l2)/2]), twin.scenario(), twin.peaks
    finally:
        twin.close()


@lru_cache(maxsize=1)
def teacher():
    from scripts.peer_credit import load_estimator
    if pc.digest(CREDIT) != CREDIT_HASH:
        raise ValueError('Unrecognized intervention ensemble')
    score, cand = load_estimator(CREDIT)
    if tuple(cand.tolist()) != MODES:
        raise ValueError('Unknown correction order')
    return score


def experiment(task):
    import torch
    torch.set_num_threads(1)
    dest, seed, speed, name, steps, n = task
    chosen = focal_pairs(seed, steps, n)
    sim = window(seed, speed, speed, steps)
    rows = []
    ref = ROOT/f'analysis_outputs/peer-speed-development-v1/v{speed}/{name}-10/{seed}/trace.npz'
    with np.load(ref) as trace:
        actions, rates = trace['actions'], trace['window_ue_mbps']
    try:
        for t in range(steps//PERIOD):
            obs = tokens(sim.c)
            a = pc.baseline(sim.c, name) if name == 'greedy' else predict(obs[None])[0]
            np.testing.assert_array_equal(a, actions[t])
            if t in chosen:
                u = chosen[t]
                original = int(a[u])
                branches = {k: branch(sim, u, k, a, actions[t+1])
                            for k in dict.fromkeys((*MODES, original))}
                if len({b[2] for b in branches.values()}) != 1:
                    raise ValueError('Unmatched propagation path or RNG state')
                np.testing.assert_allclose(branches[original][0],
                    [rates[t], rates[t:t+2].mean(0)], rtol=0, atol=1e-9)
                gains = teacher()(torch.from_numpy(obs[u:u+1]))[0].numpy()
                correction = MODES[gains.argmax()] if gains.max() > 1 else original
                peaks = np.max([b[3] for b in branches.values()], axis=0)
                for j, horizon in enumerate((100,200)):
                    row = dict(seed=seed, speed=speed, policy=name, window=t, ue=u,
                               horizon=horizon, behavior=original, scenario=branches[original][2])
                    row.update({f'peak_{k}':v for k,v in zip(pc.PEAKS,peaks)})
                    for k, tag in zip((*MODES, original), ('nc','cb2','jt2','jt3','original')):
                        delivered, loads = branches[k][0][j], branches[k][1][j]
                        row[tag+'_system'] = delivered.sum()
                        row[tag+'_own'] = delivered[u]
                        row[tag+'_others'] = delivered.sum()-delivered[u]
                        row[tag+'_discard'] = loads[3]
                        row[tag+'_payload'] = loads[0]
                    if name == 'greedy':
                        row.update(correction=correction, predicted=gains.max(),
                                   actual=branches[correction][0][j].sum()-row['original_system'])
                        row.update({f'pred_{k}':v for k,v in zip(MODES,gains)})
                    rows.append(row)
            sim.advance(a, PERIOD)
        csv_rows(dest/f'{seed}-{speed}-{name}.csv', rows)
        return rows
    finally:
        sim.close()


def run_trials(dest, pool, steps, n):
    tasks = [(dest, s, v, policy, steps, n) for s, v, policy in itertools.product(pc.DEV,SPEEDS,POLICIES)]
    rows = list(itertools.chain.from_iterable(pool.map(experiment, tasks)))
    summary = []
    for name in POLICIES:
        csv_rows(dest/f'{name}.csv', [r for r in rows if r['policy']==name])
        for speed, ms in itertools.product(SPEEDS, (100,200)):
            selected = [r for r in rows if (r['policy'],r['speed'],r['horizon'])==(name,speed,ms)]
            if len(selected) != n*len(pc.DEV):
                raise ValueError('Missing paired samples')
            for treatment, control in [('jt2','nc'),('jt2','cb2'),('cb2','nc'),('jt3','jt2')]:
                effect = dict(policy=name, speed=speed, horizon=ms, comparison=treatment+'-'+control,
                              pairs=len(selected))
                for k in ('system','own','others','payload','discard'):
                    delta = np.array([r[treatment+'_'+k]-r[control+'_'+k] for r in selected])
                    effect[k] = delta.mean()
                    if k == 'system':
                        effect['fraction_positive'] = (delta>0).mean()
                summary.append(effect)
    csv_rows(dest/'means.csv', summary)


def reference_hashes():
    files = [ROOT/f'analysis_outputs/peer-speed-development-v1/v{v}/{name}-10/{seed}/trace.npz'
             for v, name, seed in itertools.product(SPEEDS, POLICIES, pc.DEV)]
    return {p.relative_to(ROOT).as_posix():pc.digest(p) for p in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--trial', choices=('grid','focal'), default='grid')
    parser.add_argument('--samples', type=int, default=30)
    args = parser.parse_args()
    if args.steps < 20 or args.steps % PERIOD or args.jobs < 1:
        parser.error('Expected at least two complete 100 ms windows and a positive worker count')
    if args.trial == 'focal' and not (1 <= args.samples <= min(30,args.steps//PERIOD-2) and args.steps <= 500):
        parser.error('Invalid sample or reference size')
    args.root.mkdir(parents=True, exist_ok=False)
    code = sources()
    refs = reference_hashes()
    pc.write(args.root/'source_sha256.json', code)
    cfg = dict(protocol=f'peer-motion-{args.trial}-v1', seeds=pc.DEV,
             execution='deterministic', policies=POLICIES, steps=args.steps, period=PERIOD,
             settings=pc.settings('main', pc.DEV[0], args.steps), override=['seed','ue_speed'],
             actor=str(WEIGHTS), sha256=MODEL_HASH, reference_hashes=refs)
    if args.trial == 'grid':
        cfg.update(geometry=ENDS, doppler=ENDS, features=FEATURES, groups=GROUPS)
    else:
        cfg.update(speeds=SPEEDS, credit=str(CREDIT), credit_sha256=CREDIT_HASH,
                   margin=1, candidates=MODES, horizons_ms=[100,200],
                   pairs={s:focal_pairs(s,args.steps,args.samples) for s in pc.DEV})
    pc.write(args.root/'config.json', cfg)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        if args.trial == 'grid':
            run_grid(args.root, pool, args.steps)
        else:
            run_trials(args.root, pool, args.steps, args.samples)
    if sources() != code or reference_hashes() != refs:
        raise ValueError('Source or reference drift')
    pc.write(args.root/'complete.json',{p.name:pc.digest(p) for p in args.root.iterdir()})


if __name__ == '__main__':
    main()
