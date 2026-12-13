"""Compare per-UE greedy actions held for 100 s or 50 ms to the 10 ms policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.peer_study import CONF, DEFAULT, build, checked_step, choose_actions, source_hashes
import numpy as np


PROTOCOL = 'physical-peer-cadence-v1'
HORIZON = CONF['common']['objective_horizon']
PERIODS = (HORIZON, 5)


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')


def hashes():
    return source_hashes() | {'scripts/peer_cadence.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def evaluate(task):
    root, panel, seed, period = task
    base = DEFAULT / 'matrix' / panel / 'greedy' / str(seed)
    env, cfg = build(panel, seed, 'matrix', HORIZON)
    try:
        meta = load(base/'config.json')
        ref = load(base/'run.json')
        if (meta['protocol'] != CONF['protocol'] or meta['settings'] != cfg or
                meta['execution'] != 'deterministic' or meta['policy'] != 'greedy' or
                cfg['cluster_policy'] != 'dynamic' or load(base/'source_sha256.json') != source_hashes()):
            raise ValueError(f'Invalid 10 ms reference at {base}')
        c = env.env
        with np.load(base/'trace.npz') as trace:
            np.testing.assert_array_equal(trace['labels'], c.action_names)
            first = trace['actions'][0]
            reference = float(trace['rate_mbps'].sum(1).mean())
        np.testing.assert_allclose(reference, ref['sum_rate_mbps'], rtol=1e-10)
        eye, peaks = np.eye(len(c.action_names)), np.zeros(5)
        rates = np.empty((HORIZON, c.agent_num))
        actions = np.empty_like(rates, dtype=np.int16)
        geo = hashlib.sha256(c.aps_xy.tobytes()+c._radio.fading.coefficients.tobytes()+c.backhaul_caps.tobytes())
        for t in range(HORIZON):
            # Hold only mode and cluster size. Top-L membership still follows the reports.
            if t % period == 0:
                action = choose_actions(c, 'greedy')
            if t == 0:
                np.testing.assert_array_equal(action, first)
            actions[t] = action
            rates[t] = checked_step(env, action, eye, peaks)['rate'] / 1e6
            geo.update(c.users_xy.tobytes()+c.mu.tobytes())
        geo.update(repr(c._radio.rng.bit_generator.state).encode())
        if geo.hexdigest() != ref['scenario']:
            raise RuntimeError('Exogenous trajectory mismatch')
        changes = np.any(actions[1:] != actions[:-1], axis=1)
        if np.any(changes & (np.arange(1, HORIZON) % period != 0)):
            raise RuntimeError('An action changed before its scheduled refresh')
        dest = root / panel / str(period) / str(seed)
        dest.mkdir(parents=True)
        np.savez_compressed(dest/'trace.npz', rate_mbps=rates, actions=actions, labels=c.action_names)
        result = dict(panel=panel, seed=seed, period=period, scenario=ref['scenario'],
                      settings=cfg, reference_mbps=reference, mean_mbps=float(rates.sum(1).mean()),
                      change_fraction=float(np.mean(actions[1:] != actions[:-1])),
                      peaks=dict(zip(('power_w','streams','dl_ratio','ul_ratio','bit_error'), peaks.tolist())))
        write(dest/'run.json', result)
        return result
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs', type=int, default=8)
    p.add_argument('--output', type=Path, default=ROOT/'analysis_outputs'/PROTOCOL)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sources = hashes()
    write(args.output/'source_sha256.json', sources)
    write(args.output/'config.json', dict(protocol=PROTOCOL, parent=CONF, periods=PERIODS,
                                          execution='deterministic', reference_period=1))
    tasks = [(args.output, panel, seed, period) for period in PERIODS
             for panel in CONF['panels'] for seed in CONF['engineering_seeds']]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(evaluate, tasks))
    if sources != hashes():
        raise RuntimeError('Sources changed during evaluation')
    summary = {}
    for panel in CONF['panels']:
        summary[panel] = {}
        for period in PERIODS:
            runs = [r for r in rows if r['period'] == period and r['panel'] == panel]
            values = np.array([r['mean_mbps'] for r in runs])
            delta = np.array([r['reference_mbps'] for r in runs]) - values
            summary[panel][period] = dict(mean_mbps=float(values.mean()), by_seed=values.tolist(),
                                          delta_10ms_mbps=delta.tolist(), mean_delta_10ms_mbps=float(delta.mean()),
                                          change_fraction=float(np.mean([r['change_fraction'] for r in runs])))
            print(panel, period, summary[panel][period], flush=True)
    write(args.output/'summary.json', summary)


if __name__ == '__main__':
    main()
