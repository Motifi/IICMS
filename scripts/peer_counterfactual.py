"""Two-step unilateral hindsight diagnostic under the peer-CSI engineering protocol."""

import argparse
import copy
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.peer_study import CONF, build, checked_step, source_hashes
from utils.peer_baselines import choose_actions, FIXED
import numpy as np


PROTOCOL = 'physical-peer-counterfactual-v1'
LABELS = ('NC', 'CB_L2', 'JT_L2')
STEPS = 600
POINTS = tuple(range(50, 546, 45))
SAMPLE_KEY = 731


def fingerprint(core):
    """Mobility, slow gains and exogenous random streams, excluding decisions and queues."""
    h = hashlib.sha256()
    for a in (core.users_xy, core.mu, core._waypoints, core._velocity):
        h.update(a.tobytes())
    for rng in (core._rng, core._radio.rng):
        h.update(repr(rng.bit_generator.state).encode())
    return h.hexdigest()


def probe(env, step, ue, background, ids, eye, peaks, policy):
    first = []
    second = []
    first_hashes, second_hashes = set(), set()
    branches = []
    idx = ids.index(int(background[ue]))
    for act in ids:
        branch = copy.deepcopy(env)
        action = background.copy()
        action[ue] = act
        m = checked_step(branch, action, eye, peaks)
        first.append(float(m['rate'].sum() / 1e6))
        branches.append(branch)
        first_hashes.add(fingerprint(branch.env))
    # All comparisons use the same next actions of the 29 other UEs.
    common_next = choose_actions(branches[idx].env, policy)
    for branch in branches:
        row = []
        for act in ids:
            continuation = copy.deepcopy(branch)
            action = common_next.copy()
            action[ue] = act
            m = checked_step(continuation, action, eye, peaks)
            row.append(float(m['rate'].sum() / 1e6))
            second_hashes.add(fingerprint(continuation.env))
            continuation.close()
        second.append(row)
        branch.close()
    if len(first_hashes) != 1 or len(second_hashes) != 1:
        raise RuntimeError('Exogenous trajectory mismatch across branches')
    return dict(step=step, ue=ue, base_index=idx, next_base_index=ids.index(int(common_next[ue])),
                first_mbps=first, second_mbps=second, first_state=first_hashes.pop(),
                second_state=second_hashes.pop())


def run(task):
    panel, seed, policy, labels = task
    env, cfg = build(panel, seed, 'matrix', STEPS)
    c = env.env
    eye = np.eye(len(c.action_names))
    ids = [list(c.action_names).index(k) for k in labels]
    rng = np.random.default_rng([SAMPLE_KEY, seed])
    focal = dict(zip(POINTS, rng.permutation(c.agent_num).tolist()))
    peaks = np.zeros(5)
    rates, records = [], []
    for step in range(STEPS):
        action = choose_actions(c, policy)
        if step in focal:
            records.append(probe(env, step, focal[step], action, ids, eye, peaks, policy))
        m = checked_step(env, action, eye, peaks)
        rates.append(float(m['rate'].sum() / 1e6))
        if records and step - records[-1]['step'] in (0, 1):
            r = records[-1]
            i, j = r['base_index'], r['next_base_index']
            same = step == r['step']
            expected = r['first_mbps'][i] if same else r['second_mbps'][i][j]
            state = r['first_state'] if same else r['second_state']
            if abs(rates[-1] - expected) > 1e-7 or fingerprint(c) != state:
                raise RuntimeError('Background trajectory differs from its cloned branch')
    result = dict(panel=panel, seed=seed, settings=cfg, physical=asdict(c.physical_parameters),
                  records=records, trajectory_mean_mbps=float(np.mean(rates)),
                  maxima=dict(zip(('power_w', 'streams', 'dl_ratio', 'ul_ratio', 'bit_error'), peaks.tolist())))
    env.close()
    return result


def describe(records, labels):
    first = np.array([r['first_mbps'] for r in records])
    second = np.array([r['second_mbps'] for r in records])
    i = np.arange(len(records))
    best = first.argmax(1)
    gain = first.max(1) - first[i, [r['base_index'] for r in records]]
    groups = ['NC', 'CB', 'JT']
    by_mode = np.stack([first[:,[k.startswith(m) for k in labels]].max(1) for m in groups], axis=1)
    lead = first.max(1) - np.partition(by_mode, -2, axis=1)[:, -2]
    two_step = (first + second.max(2)) / 2
    loss = two_step.max(1) - two_step[i, best]
    return dict(n=len(records), one_step_gain_over_background_mbps=float(gain.mean()),
                one_step_gain_over_one=int((gain > 1).sum()),
                strict_leads_by_one=dict(zip(groups, np.bincount(by_mode.argmax(1)[lead>1], minlength=3).tolist())),
                reversals_over_point1=int((loss > .1).sum()), reversals_over_one=int((loss > 1).sum()),
                mean_two_step_gain_mbps=float(loss.mean()), max_two_step_gain_mbps=float(loss.max()))


def hashes():
    return source_hashes() | {Path(__file__).relative_to(ROOT).as_posix(): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--background', choices=('gap','greedy'), default='gap')
    args = parser.parse_args()
    labels = FIXED if args.background == 'greedy' else LABELS
    protocol = PROTOCOL + '-' + args.background
    output = ROOT / 'analysis_outputs' / protocol
    paths = [(p, s, args.background, labels) for p in CONF['panels'] for s in CONF['engineering_seeds']]
    sources = hashes()
    config = dict(protocol=protocol, parent=CONF['protocol'], seeds=CONF['engineering_seeds'],
                  panels=CONF['panels'], settings=CONF['common'] | dict(objective_horizon=STEPS, peer_csi='matrix'),
                  background=args.background, steps=STEPS, points=POINTS, sample_key=SAMPLE_KEY, actions=labels,
                  note='Offline hindsight only. All branches use identical factual background actions.')
    output.mkdir(parents=True, exist_ok=True)

    def write(name, value):
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

    write('config.json', config)
    write('source_sha256.json', sources)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        raw = []
        for result in pool.map(run, paths):
            raw.append(result)
            print(result['panel'], result['seed'], describe(result['records'],labels), flush=True)
    if hashes() != sources:
        raise RuntimeError('Sources changed during the diagnostic')
    write('raw.json', raw)
    summary = {}
    for name in CONF['panels']:
        runs = [r for r in raw if r['panel'] == name]
        summary[name] = dict(pooled=describe([row for r in runs for row in r['records']],labels),
                             by_seed={r['seed']: describe(r['records'],labels) for r in runs})
        print(name, summary[name]['pooled'])
    write('summary.json', summary)


if __name__ == '__main__':
    main()
