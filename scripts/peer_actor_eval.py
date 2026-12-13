"""Evaluate engineering actors and fixed warm starts on paired matrix/main prefixes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.peer_study import CONF, DEFAULT, build, checked_step, choose_actions, source_hashes
from envs.physical_downlink import PhysicalParameters
import numpy as np
import torch
from algorithms.algorithm.r_actor_critic import R_Actor

CONTROLS = ('NC', 'CB_L2', 'gap', 'greedy')
VARIANTS = ('mlp', 'temporal', 'ranked')
PEAKS = ('power_w', 'streams', 'dl_ratio', 'ul_ratio', 'bit_error')


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding='utf-8'))


def write(file, value):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(file)


def settings(seed, steps):
    lo, hi = CONF['panels']['main']
    return dict(CONF['common'], seed=seed, peer_csi='matrix', backhaul_lo=lo * 1e6,
                backhaul_hi=hi * 1e6, objective_horizon=steps)


def verify_training(config):
    # Runner settings, training seed and rollout horizon can differ from evaluation.
    expected = settings(0, 1)
    mismatch = [k for k, v in expected.items()
                if k not in ('seed', 'objective_horizon') and config.get(k) != v]
    if mismatch or config.get('channel_file') or not config.get('reset_ues', 1):
        raise ValueError(f'Training environment differs from matrix/main: {mismatch}')
    if PhysicalParameters.from_args(argparse.Namespace(**config)) != PhysicalParameters.from_args(
            argparse.Namespace(**expected)):
        raise ValueError('Physical radio settings differ from matrix/main')
    if config['joint_action_head'] != 'flat' or not config['share_policy']:
        raise ValueError('Expected a shared actor with the flat nine-action head')


def metrics(rates, actions, labels):
    if (rates.shape != actions.shape or not np.isfinite(rates).all() or np.any(rates < 0)
            or actions.min() < 0 or actions.max() >= len(labels)):
        raise ValueError('Invalid rate or action trace')
    shares = {label: float(np.mean(actions == i)) for i, label in enumerate(labels)}
    return dict(sum_rate_mbps=float(rates.sum(1).mean()), action_share=shares,
                mode_share={m: sum(x for name, x in shares.items() if name.startswith(m))
                            for m in ('NC', 'CB', 'JT')})


def controls(seed, steps, sources):
    runs = {}
    full = CONF['common']['objective_horizon']
    cfg = settings(seed, full)
    physical = asdict(PhysicalParameters.from_args(argparse.Namespace(**cfg)))
    for name in CONTROLS:
        d = DEFAULT / 'matrix' / 'main' / name / str(seed)
        meta = read(d / 'config.json')
        run = read(d / 'run.json')
        if (meta['settings'] != cfg or meta['physical'] != physical or meta['protocol'] != CONF['protocol']
                or meta['execution'] != 'deterministic' or meta['policy'] != name or meta['panel'] != 'main'
                or read(d / 'source_sha256.json') != sources
                or (run['policy'], run['seed'], run['kind'], run['panel'], run['steps'])
                != (name, seed, 'matrix', 'main', full)):
            raise ValueError(f'Incompatible control: {d}')
        peaks = np.array([run['peaks'][k] for k in PEAKS])
        if not (peaks <= [.200001, 4, 1.000001, 1.000001, .001]).all():
            raise ValueError(f'Invalid control accounting: {d}')
        with np.load(d / 'trace.npz') as trace:
            rates, actions, labels = trace['rate_mbps'], trace['actions'], trace['labels'].tolist()
        if rates.shape != (full, cfg['num_agents']) or rates.shape != actions.shape:
            raise ValueError(f'Incomplete control: {d}')
        np.testing.assert_allclose(rates.sum(1).mean(), run['sum_rate_mbps'], rtol=1e-10)
        runs[name] = dict(**metrics(rates[:steps], actions[:steps], labels),
                          labels=labels, first_actions=actions[0].tolist(), full_trace_peaks=run['peaks'],
                          full_scenario=run['scenario'], trace_sha256=digest(d / 'trace.npz'))
    if len({r['full_scenario'] for r in runs.values()}) != 1:
        raise ValueError('Control trajectories are not paired')
    return runs


@torch.inference_mode()
def rollout(task):
    root, variant, stage, seed, steps, references, hashes = task
    folder = root / variant
    cfg_file = folder / 'run1/config.json'
    checkpoint = folder / ('init/actor.pt' if stage == 'init' else 'run1/models/actor.pt')
    if digest(cfg_file) != hashes['config'] or digest(checkpoint) != hashes[stage]:
        raise ValueError('Model artifacts changed during evaluation')
    args = argparse.Namespace(**read(cfg_file))
    env, _ = build('main', seed, 'matrix', steps)
    try:
        c = env.env
        labels = list(c.action_names)
        if labels != args.resolved_joint_action_names or env.signal_obs_dim != args.resolved_obs_dim:
            raise ValueError('Actor observation or action mapping mismatch')
        for name, ref in references.items():
            if labels != ref['labels'] or choose_actions(c, name).tolist() != ref['first_actions']:
                raise ValueError(f'Control initial action mismatch for {name} at seed {seed}')
        actor = R_Actor(args, env.observation_space[0], env.action_space[0], torch.device('cpu'))
        actor.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        actor.eval()
        state = torch.zeros(c.agent_num, args.recurrent_N, args.hidden_size)
        masks = torch.ones(c.agent_num, 1)
        rates = np.empty((steps, c.agent_num))
        actions = np.empty_like(rates, dtype=np.int16)
        eye, peaks = np.eye(len(labels)), np.zeros(len(PEAKS))
        geo = hashlib.sha256(c.aps_xy.tobytes()+c._radio.fading.coefficients.tobytes()+c.backhaul_caps.tobytes())
        for t in range(steps):
            # build() has already reset once. step_compact updates this exact frame history.
            obs = c._obs_history.reshape(c.agent_num, -1)
            action, _, state = actor(obs, state, masks, deterministic=True)
            actions[t] = action.reshape(c.agent_num).numpy()
            m = checked_step(env, actions[t], eye, peaks)
            rates[t] = m['rate'] / 1e6
            geo.update(c.users_xy.tobytes()+c.mu.tobytes())
        geo.update(repr(c._radio.rng.bit_generator.state).encode())
        scenario = geo.hexdigest()
        if steps == CONF['common']['objective_horizon'] and scenario != references['NC']['full_scenario']:
            raise ValueError('Actor and control channel path mismatch')
        dest = root / 'evaluation' / variant / stage / str(seed)
        dest.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest/'trace.npz', rate_mbps=rates, actions=actions, labels=labels)
        run = dict(variant=variant, stage=stage, seed=seed, scenario=scenario,
                   peaks=dict(zip(PEAKS, peaks.tolist())), actor_sha256=hashes[stage],
                   **metrics(rates, actions, labels))
        write(dest/'run.json', run)
        return run
    finally:
        env.close()


def compare(rows, seeds):
    rates = {k: np.array([v[s]['sum_rate_mbps'] for s in seeds]) for k, v in rows.items()}
    summary = {}
    for name, series in rates.items():
        diffs = {}
        if name not in CONTROLS:
            targets = list(CONTROLS)
            if name.endswith('/final'):
                targets.append(name.split('/')[0] + '/init')
            for ref in targets:
                delta = series - rates[ref]
                diffs[ref] = dict(mean_mbps=float(delta.mean()), wins=int((delta > 0).sum()),
                                  paired_mbps=dict(zip(seeds, delta.tolist())))
        summary[name] = dict(mean_mbps=float(series.mean()), by_seed=dict(zip(seeds, series.tolist())),
                             mode_share={m:float(np.mean([rows[name][s]['mode_share'][m] for s in seeds]))
                                         for m in ('NC', 'CB', 'JT')}, vs=diffs)
        print(name, round(series.mean(), 4), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--horizon', type=int, default=500)
    p.add_argument('--seeds', type=int, nargs='+', choices=CONF['engineering_seeds'], default=CONF['engineering_seeds'])
    p.add_argument('--variants', nargs='+', choices=VARIANTS, default=VARIANTS)
    a = p.parse_args()
    if a.jobs < 1 or not 1 <= a.horizon <= CONF['common']['objective_horizon']:
        p.error('Positive jobs and a horizon within the stored control trajectories are required')
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.variants)) != len(a.variants):
        p.error('Duplicate seed or actor variant')
    sources = source_hashes()
    refs = {s:controls(s, a.horizon, sources) for s in a.seeds}
    models = {}
    for variant in a.variants:
        folder = a.root / variant
        verify_training(read(folder/'run1/config.json'))
        models[variant] = {k:digest(folder/f) for k,f in
                           [('config','run1/config.json'), ('init','init/actor.pt'), ('final','run1/models/actor.pt')]}
    dest = a.root / 'evaluation'
    config = dict(protocol='peer-actor-development-v1', baseline_protocol=CONF['protocol'],
                  seeds=a.seeds, steps=a.horizon, seconds=a.horizon*CONF['common']['slot_dt'],
                  execution='deterministic', phase='engineering', panel='main', kind='matrix',
                  settings={s:settings(s,a.horizon) for s in a.seeds}, models=models)
    files = [Path(__file__), *sorted((ROOT/'algorithms').rglob('*.py')), ROOT/'utils/util.py']
    sources.update({f.relative_to(ROOT).as_posix():digest(f) for f in files})
    if (dest/'config.json').exists() and (read(dest/'config.json') != json.loads(json.dumps(config))
                                         or read(dest/'source_sha256.json') != sources):
        raise ValueError('Existing evaluation has incompatible settings or source hashes')
    write(dest/'config.json', config)
    write(dest/'source_sha256.json', sources)
    rows = {name:{seed:refs[seed][name] for seed in a.seeds} for name in CONTROLS}
    tasks = [(a.root, v, stage, s, a.horizon, refs[s], models[v])
             for v in a.variants for stage in ('init', 'final') for s in a.seeds]
    paths = {}
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for run in pool.map(rollout, tasks):
            seed = run['seed']
            if paths.setdefault(seed, run['scenario']) != run['scenario']:
                raise ValueError('Mismatched actor channel trajectory')
            rows.setdefault(run['variant'] + '/' + run['stage'], {})[seed] = run
    write(dest/'summary.json', dict(config=config, summary=compare(rows, a.seeds), runs=rows))


if __name__ == '__main__':
    main()
