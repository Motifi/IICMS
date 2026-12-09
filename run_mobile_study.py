"""Run one registered experiment cell, select snapshots, and persist paired trajectories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT / 'mobile_protocol.json').read_text(encoding='utf-8-sig'))
OUT = ROOT / 'analysis_outputs' / P['protocol']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf8')
    tmp.replace(path)


def manifest():
    paths = [*ROOT.glob('*.py'), ROOT / 'mobile_protocol.json']
    for name in ('algorithms', 'envs', 'utils', 'runner'):
        paths.extend((ROOT / name).rglob('*.py'))
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def execute(script, values, flags, log):
    command = [sys.executable, '-u', str(ROOT / script)]
    for key, value in values.items():
        command.extend(['--' + key, str(value)])
    command.extend('--' + key for key in flags)
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    with log.open('w', encoding='utf8') as stream:
        stream.write(json.dumps(command) + '\n')
        stream.flush()
        subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def tuning_cell(actor, speed, lr):
    return OUT / 'tune' / f'v{speed}' / f'{actor}_lr{lr:g}'


def freeze():
    selected = {}
    rssi = {}
    for speed in P['speeds']:
        selected[str(speed)] = {}
        for actor in ('transformer', 'mlp'):
            candidates = []
            for lr in P['candidate_lrs']:
                cell = tuning_cell(actor, speed, lr)
                result = read(cell / 'result.json')
                if result['training_sources'] != training_manifest():
                    raise ValueError(f'Changed training source for {cell}')
                candidates.append((result['rate_mbps'], lr))
            selected[str(speed)][actor] = max(candidates)[1]
        calibration = ROOT / 'analysis_outputs/mobile_rssi_registered' / f'v{speed}' / 'calibration' / 'rssi_threshold_calibration.json'
        data = read(calibration)
        if data['validation_seed_range'] != P['tuning_seeds'] or data['horizon'] != P['horizon']:
            raise ValueError(f'RSSI calibration panel mismatch at {speed}')
        for filename, digest in data['source_sha256'].items():
            if hashlib.sha256((ROOT/filename).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Stale RSSI calibration: {filename}')
        rssi[str(speed)] = data['selected']['per_policy']
    lock = {'sources': manifest(), 'selected_lr': selected, 'rssi': rssi}
    path = OUT / 'freeze.json'
    if path.exists() and read(path) != lock:
        raise ValueError('Frozen experiment differs from the current experiment')
    write(path, lock)


def training_manifest():
    return {k:v for k,v in manifest().items() if k.startswith(('algorithms/', 'envs/', 'runner/', 'utils/'))
            or k in ('config.py','train_main.py','mobile_protocol.json','evaluate_iicms.py','select_best_checkpoint.py')}


def cell(stage, actor, speed, seed=None, lr=None):
    engineering = stage == 'accept'
    formal = stage == 'formal'
    if engineering:
        seed, lr = P['engineering_train_seed'], 0.0001
    elif formal:
        lock = read(OUT / 'freeze.json')
        if manifest() != lock['sources'] or seed not in P['train_seeds']:
            raise ValueError('Source freeze or training seed mismatch')
        group = 'transformer' if 'transformer' in actor else 'mlp'
        lr = lock['selected_lr'][str(speed)][group]
    else:
        if actor not in ('mlp','transformer') or lr not in P['candidate_lrs']:
            raise ValueError('Unregistered tuning candidate')
        seed = P['tuning_train_seed']
    signature = training_manifest()
    revision = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:12]
    group = f'accept_{revision}' if engineering else stage
    folder = tuning_cell(actor, speed, lr) if stage == 'tune' else OUT / group / f'v{speed}' / f'{actor}_s{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'result.json').exists():
        result = read(folder / 'result.json')
        if result['training_sources'] != signature:
            raise ValueError(f'Stale experiment cell: {folder}')
        return result
    name = f'mobile_v1_{group}_v{speed}_{actor}_s{seed}_lr{lr:g}'
    common = P['common']
    parent = ROOT / 'results' / common['env_name'] / common['scenario_name'] / 'mappo' / name
    episodes = 1 if engineering else 20
    selection_seed = P['engineering_selection_seed'] if engineering else P['selection_seeds'][0]
    settings = common | P['actors'][actor] | dict(
        experiment_name=name, ue_speed=speed, seed=seed, lr=lr,
        n_rollout_threads=1 if engineering else P['workers'], vec_env='subproc',
        episode_length=2 if engineering else P['episode_length'],
        num_mini_batch=1 if engineering else 100,
        num_env_steps=2 if engineering else P['formal_steps' if formal else 'tuning_steps'],
        validation_episodes=episodes, validation_horizon=P['horizon'], validation_seed_start=selection_seed,
        validation_interval_steps=P['selection_interval'],
        save_interval=1 if engineering or not formal else P['selection_interval']//(P['workers']*P['episode_length']))
    prior = sorted(parent.glob('run*'), key=lambda p: int(p.name[3:])) if parent.exists() else []
    if prior and (folder / 'sources.json').exists() and read(folder / 'sources.json') != signature:
        raise ValueError(f'Partial run under different sources: {folder}')
    write(folder / 'sources.json', signature)
    if not prior or not (prior[-1]/'train_completed.json').exists():
        if prior and (prior[-1]/'models/training_state.pt').exists():
            settings['resume_training_state'] = prior[-1]/'models/training_state.pt'
        execute('train_main.py', settings, ['use_feature_normalization','save_training_state','save_checkpoint_snapshots'], folder/'train.log')
    run = max(parent.glob('run*'), key=lambda p: int(p.name[3:]))
    if not (run/'checkpoint_selection.json').exists():
        execute('select_best_checkpoint.py', dict(run_dir=run, seed_start=selection_seed, episodes=episodes,
                horizon=P['horizon'], metric='system_se'), [], folder/'selection.log')
    panel = P['blind_seeds'][0] if formal else P['engineering_evaluation_seed'] if engineering else P['tuning_seeds'][0]
    execute('evaluate_iicms.py', dict(run_dir=run, seed_start=panel, horizon=P['horizon'], episodes=episodes,
        checkpoint='best', phase='test' if formal else 'diagnostic' if engineering else 'validation',
        policy_label=actor, out=run/'evaluation_deterministic'), [], folder/'evaluation.log')
    evaluation = run/'evaluation_deterministic'/f'{run.name}.json'
    result = read(evaluation)
    if len(result['scenarios']) != episodes or result['objective_seconds'] != 100:
        raise RuntimeError('Invalid evaluation trajectory')
    record = {'run':str(run), 'evaluation':str(evaluation), 'rate_mbps':result['sum_rate_mbps'], 'training_sources':signature}
    write(folder/'result.json', record)
    print(stage, actor, speed, record['rate_mbps'], flush=True)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('accept','tune','freeze','formal'))
    parser.add_argument('--actor', choices=P['actors'], default='mlp')
    parser.add_argument('--speed', type=int, choices=P['speeds'], default=0)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--lr', type=float)
    args = parser.parse_args()
    if args.stage == 'freeze':
        freeze()
    else:
        cell(args.stage, args.actor, args.speed, args.seed, args.lr)
