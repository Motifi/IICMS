"""A local test linking pilot geometry to single-user changes in unique delivery.

A single held-out development history gives 30 distinct policy questions.
Interventions are unilateral, with the other 29 requests held at the graph
decision. The 30 resulting contrasts must never be added as simultaneous
gains. There is no model selection, policy update or confirmatory input.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == '__main__':
    for key in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
    from scripts.wcl_host import bind
    MASK = bind()

import numpy as np
from scripts.peer_control import digest, write
from scripts.wcl_clusters import bounds, projected
from scripts.wcl_eval import code, expand_trials, fingerprint
from scripts.wcl_heterogeneous import configure
from scripts.wcl_inertia import controller
from scripts.wcl_policy import radio, read
from scripts.wcl_sensitivity import request
from scripts.wcl_window import StudyWindow, affinity


ALTERNATIVES = np.array([8, 0, 1], dtype=np.int8)  # NC, JT-L2, JT-L3
CONTROLS = ['NC', 'JT2', 'JT3']
RECIPE = ROOT/'configs/wcl_demo.json'
SPEEDS = [3, 15, 30]
SOLVERS = [ROOT/'scripts'/f'wcl_{s}.py' for s in ('nulling', 'clusters')]


def specification(smoke):
    graph = read(RECIPE)[0]
    if (graph['name'] != 'graph' or graph.get('taps', 64) != 64
            or graph['predictor'] != 'calibrated' or not graph['suppress_cb']
            or graph['precoder'] != {'spatial': 'full'}):
        raise ValueError('Unexpected development controller')
    arm, = expand_trials([graph], [827], 'base')
    layouts = [31510198] if smoke else list(range(31510200, 31510232))
    return dict(stage='smoke' if smoke else 'development', warmup=5, horizon=60,
                layouts=layouts, speeds=[15] if smoke else SPEEDS, arm=arm,
                requests=ALTERNATIVES.tolist(), bootstrap=50000, bootstrap_seed=261218,
                threshold=.5, noise=.2, common_taps=64, numpy=np.__version__)


def score(gain, speed):
    """Extract three reported sites and the two real pilot partners for each user."""
    if (gain.shape != (30, 30) or not np.isfinite(gain).all() or gain.min() <= 0
            or speed not in SPEEDS):
        raise ValueError('Invalid reported gain or nominal development speed')
    aps = np.argsort(-gain, kind='stable')[:, :3]
    users = (np.arange(30)[:, None] + np.arange(0, 30, 10)[None, :]) % 30
    tables = gain[users[:, None, :], aps[:, :, None]]
    scores = np.array([bounds(a, 0, .2, speed)['retained_upper'] for a in tables])
    return aps, users, scores


def fraction(local):
    """Ratio of 40 projected powers to 40 unconstrained powers per user."""
    if local.shape != (40, 30, 3, 3, 4) or not np.isfinite(local).all():
        raise ValueError('Expected 40 local predictions for each user, site, co-pilot and antenna')
    z = local.transpose(0, 1, 2, 4, 3).reshape(-1, 12, 3).astype(np.complex128)
    residual, _ = projected(z, 0)
    denom = np.sum(np.abs(z[..., 0])**2, axis=1).reshape(40, 30).sum(0)
    if np.any(denom <= 0):
        raise ValueError('No predicted signal')
    return residual.reshape(40, 30).sum(0) / denom


def observe(sim, actions, aps, users):
    """Collect synchronous local estimates without changing the beam computation."""
    state = sim.radio.beam_policy
    original = state.compute
    samples = []

    def collect(local, *args):
        samples.append(local[users[:, None, :], aps[:, :, None]].copy())
        return original(local, *args)

    state.compute = collect
    try:
        rate, load = sim.step(actions)
    finally:
        del state.compute
    return rate, load, np.stack(samples)


def indices(actions):
    if actions.shape != (30,) or not np.isin(actions, ALTERNATIVES).all():
        raise ValueError('All graph requests must be NC, JT2 or JT3')
    return np.argmax(actions[:, None] == ALTERNATIVES, axis=1)


def simulate(cfg, layout, speed, mask):
    if affinity() != mask or layout not in cfg['layouts'] or speed not in cfg['speeds']:
        raise ValueError('Unexpected affinity, development layout or speed')
    arm = cfg['arm']
    control = controller(arm)
    sim = StudyWindow('main', layout, cfg['horizon'], speed, radio(arm['radio']))
    try:
        configure(sim, layout, speed, 'base', arm['predictor'])
        history = []
        for _ in range(cfg['warmup']):
            action = request(control, sim.c, arm)
            history.append(action.copy())
            sim.step(action)
        actions = request(control, sim.c, arm)
        chosen = indices(actions)
        r = sim.c._radio_report
        if r.ready_at > sim.radio.time + 1.e-12:
            raise ValueError('Slow report unavailable')
        gain = r.gain * sim.radio.power / sim.radio.noise
        aps, users, scores = score(gain, speed)
        rates, loads = np.empty((30, 3, 30)), np.empty((30, 3, 4))
        reference = sim.fork()
        try:
            original, load, raw = observe(reference, actions.copy(), aps, users)
            scenario, peaks = reference.scenario(), reference.peaks.copy()
            if cfg['stage'] == 'smoke':
                check = sim.fork()
                try:
                    a, b = check.step(actions.copy())
                    if (not np.array_equal(a, original) or not np.array_equal(b, load)
                            or check.scenario() != scenario):
                        raise ValueError('Observer changed the deployment')
                finally:
                    check.close()
        finally:
            reference.close()
        for k in range(30):
            for j, a in enumerate(ALTERNATIVES):
                if j == chosen[k]:
                    rates[k, j], loads[k, j] = original, load
                    continue
                twin = sim.fork()
                try:
                    changed = actions.copy()
                    changed[k] = a
                    rates[k, j], loads[k, j] = twin.step(changed)
                    if twin.scenario() != scenario or twin.t != cfg['horizon']:
                        raise ValueError('Intervention changed physical randomness or duration')
                    peaks = np.maximum(peaks, twin.peaks)
                finally:
                    twin.close()
        return dict(gain=gain, aps=aps, users=users, score=scores, raw=raw, retained=fraction(raw),
                    actions=actions, history=np.asarray(history), rates=rates, loads=loads,
                    peaks=peaks, scenario=scenario, first=sim.first.hexdigest(), mask=mask or 0,
                    layout=layout, speed=speed)
    finally:
        sim.close()


def check_record(values, layout, speed, mask):
    z = values
    if (int(z['layout']) != layout or int(z['speed']) != speed or int(z['mask']) != (mask or 0)
            or np.shape(z['history']) != (5, 30) or np.shape(z['rates']) != (30, 3, 30)
            or np.shape(z['loads']) != (30, 3, 4) or np.shape(z['peaks']) != (5,)
            or not np.all(z['peaks'] <= [.200001, 4, 1.000001, 1.000001, .001])
            or any(x.min() < 0 or not np.isfinite(x).all() for x in [z['rates'], z['loads']])):
        raise ValueError('Invalid intervention record')
    observed = score(z['gain'], speed)
    for key, expected in zip(('aps', 'users', 'score'), observed):
        if not np.allclose(z[key], expected, rtol=0., atol=1.e-11):
            raise ValueError('Changed geometry')
    if not np.allclose(z['retained'], fraction(z['raw']), rtol=0., atol=1.e-11):
        raise ValueError('Projection changed')
    chosen = indices(z['actions'])
    for key in ('rates', 'loads'):
        a = z[key][np.arange(30), chosen]
        if not np.all(a == a[:1]):
            raise ValueError('Original rollout is not shared identically')
    return chosen


def measures(z, chosen):
    """Absolute and paired rates for a uniformly chosen unilateral intervention."""
    ids = np.arange(30)
    rate = z['rates'].sum(2)
    own = z['rates'][ids, :, ids]
    cost = z['loads'][:, :, :2].sum(2)
    system = rate[ids, chosen]
    result = dict(score=z['score'], retained=z['retained'],
                  own_3v2=own[:, 2]-own[:, 1], system_3v2=rate[:, 2]-rate[:, 1],
                  dl_3v2=cost[:, 2]-cost[:, 1], wins_3v2=(rate[:, 2] > rate[:, 1]).astype(float),
                  best_minus_graph=rate.max(1)-system)
    result['rest_3v2'] = result['system_3v2'] - result['own_3v2']
    for i, mode in enumerate(CONTROLS):
        result['choose_'+mode] = (chosen == i).astype(float)
        result['graph_minus_'+mode] = system-rate[:, i]
    return result


def summary(data, cfg):
    layouts, speeds = cfg['layouts'], cfg['speeds']
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    n = len(layouts)
    weights = rng.multinomial(n, [1./n]*n, size=cfg['bootstrap'])
    weights = np.vstack((np.ones(n), weights))
    rows = []
    columns = list(data[layouts[0], speeds[0]])
    for v in [*speeds, 'mean']:
        by_speed = speeds if v == 'mean' else [v]
        a = np.array([[np.stack([data[i, s][k] for k in columns], axis=-1) for s in by_speed]
                      for i in layouts]).reshape(n, -1, len(columns))
        high = a[..., columns.index('score')] >= cfg['threshold']
        groups = {'all': np.ones_like(high), 'high': high, 'low': ~high}
        values, counts = {}, {}
        for label, selected in groups.items():
            denominator = weights @ selected.sum(1)
            if np.any(denominator == 0):
                raise ValueError('A sampled group was empty')
            values[label] = (weights @ (a * selected[..., None]).sum(1)) / denominator[:, None]
            counts[label] = int(denominator[0])
        values['high_minus_low'] = values['high'] - values['low']
        for group, matrix in values.items():
            for i, name in enumerate(columns):
                lo, hi = np.quantile(matrix[1:, i], [.025, .975])
                rows.append(dict(speed=v, group=group, count=counts.get(group, ''), metric=name,
                                 value=matrix[0, i], lo=lo, hi=hi))
    return rows


def run(output, smoke, mask):
    cfg = specification(smoke)
    src = code([*SOLVERS, RECIPE, Path(__file__)])
    key = fingerprint([src, cfg])
    if output.exists():
        if ((output/'completed.json').exists() or read(output/'config.json') != cfg
                or read(output/'source_sha256.json') != src):
            raise ValueError('Completed or different local study')
    else:
        output.mkdir(parents=True)
        write(output/'config.json', cfg)
        write(output/'source_sha256.json', src)
    data, hashes, first = {}, {}, {}
    peak = np.zeros(5)
    start = time.perf_counter()
    for layout in cfg['layouts']:
        for speed in cfg['speeds']:
            file = output/f'{layout}-{speed}.npz'
            sidecar = file.with_suffix('.json')
            if not sidecar.exists():
                temp = file.with_suffix('.part.npz')
                np.savez_compressed(temp, **simulate(cfg, layout, speed, mask))
                temp.replace(file)
                write(sidecar, dict(sha256=digest(file), key=key))
            hashes[sidecar.name] = digest(sidecar)
            hashes[file.name] = digest(file)
            if read(sidecar) != dict(sha256=hashes[file.name], key=key):
                raise ValueError('Wrong diagnostic source')
            with np.load(file, allow_pickle=False) as f:
                z = dict(f)
            if first.setdefault(layout, str(z['first'])) != str(z['first']):
                raise ValueError('Mismatched initial layout across speeds')
            choice = check_record(z, layout, speed, mask)
            data[layout, speed] = measures(z, choice)
            peak = np.maximum(peak, z['peaks'])
        print('layouts', len(first), 'seconds', round(time.perf_counter()-start, 2), flush=True)
    if cfg != specification(smoke) or src != code([*SOLVERS, RECIPE, Path(__file__)]):
        raise ValueError('Source or model drift')
    rows = summary(data, cfg)
    report = output/'comparisons.csv'
    with report.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name in ['comparisons.csv', 'config.json', 'source_sha256.json']:
        hashes[name] = digest(output/name)
    write(output/'completed.json', dict(stage=cfg['stage'], paired=True, signature=key, affinity=mask,
          states=len(data), interventions=30*len(data), peaks=peak.tolist(), hashes=hashes,
          checked_steps=(67 if smoke else 66)*10*len(data), seconds=time.perf_counter()-start))
    print('verified', len(data), 'states', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.output, args.smoke, MASK)
