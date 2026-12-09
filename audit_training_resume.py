"""Exercise exact shared MAPPO resume through the normal training CLI."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


def assert_equal(a, b, key):
    if isinstance(a, torch.Tensor):
        if not torch.equal(a, b) or a.dtype != b.dtype:
            raise AssertionError(key)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b, err_msg=key)
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError(key)
        for name in a:
            assert_equal(a[name], b[name], f'{key}.{name}')
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise AssertionError(key)
        for i, (left, right) in enumerate(zip(a, b)):
            assert_equal(left, right, f'{key}[{i}]')
    elif a != b:
        raise AssertionError(f'{key}: {a!r} != {b!r}')


def train(root, workers, updates, name, resume=None, gpu=False):
    horizon = 3
    stride = horizon * workers
    cmd = [sys.executable, 'train_main.py', '--algorithm_name', 'mappo',
           '--env_name', 'resume_audit', '--experiment_name', f'w{workers}_{name}',
           '--n_training_threads', '1', '--n_rollout_threads', str(workers),
           '--vec_env', 'subproc' if workers > 1 else 'dummy', '--hidden_size', '32',
           '--actor_backbone', 'mlp', '--critic_backbone', 'mlp', '--joint_action_head', 'flat',
           '--seed', '87503', '--num_agents', '4', '--num_aps', '5', '--cluster_sizes', '2,3,4,5',
           '--obs_frames', '2', '--obs_neighbor_ues', '1', '--obs_ap_competition', '1', '--obs_include_xy', '1',
           '--reward_mode', 'team_rate', '--qos_penalty_weight', '0', '--slot_dt', '0.02',
           '--fronthaul_queue', '1', '--fronthaul_buffer_s', '0.5', '--csi_aging', '1',
           '--radio_model', 'physical', '--episode_length', str(horizon), '--ppo_epoch', '2',
           '--num_env_steps', str(stride * updates), '--validation_interval_steps', str(stride),
           '--validation_episodes', '1', '--validation_horizon', '3', '--validation_seed_start', '87504',
           '--log_interval', '1', '--save_training_state', '--save_checkpoint_snapshots']
    if not gpu:
        cmd += ['--cuda']  # Historical CLI uses this flag to force CPU.
    if resume:
        cmd += ['--resume_training_state', str(resume / 'models/training_state.pt')]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=root,
                            env={**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'})
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return Path(next(line.removeprefix('[run_dir] ') for line in result.stdout.splitlines()
                     if line.startswith('[run_dir] ')))


def compare_trajectory(env_a, env_b):
    rewards = []
    for step in range(4):
        indices = (np.arange(env_a.num_agent) + step) % env_a.joint_num_actions
        actions = np.eye(env_a.joint_num_actions)[indices]
        output = env_a.step_compact(actions)
        assert_equal(output, env_b.step_compact(actions), f'trajectory step {step}')
        assert_equal(env_a.env.users_xy, env_b.env.users_xy, 'trajectory coordinates')
        rewards.append(np.asarray(output[1]).flatten().tolist())
    return rewards


def raw_rewards(run):
    path = run / 'reward_proposed.npy'
    if path.exists():
        return np.load(path, allow_pickle=False)
    from scipy.io import loadmat
    return loadmat(run / 'reward_proposed.mat')['reward_proposed']


def compare(root, workers, gpu=False):
    full = train(root, workers, 2, 'full', gpu=gpu)
    prefix = train(root, workers, 1, 'prefix', gpu=gpu)
    resumed = train(root, workers, 2, 'resumed', prefix, gpu=gpu)
    states = [torch.load(run / 'models/training_state.pt', map_location='cpu', weights_only=False)
              for run in (full, resumed)]
    fields = ['steps', 'actor', 'critic', 'actor_optimizer', 'critic_optimizer', 'normalizer',
              'buffer', 'python', 'numpy', 'torch', 'cuda', 'next_validation_step', 'raw_rewards']
    if gpu and (not states[0]['cuda'] or not states[0]['normalizer']):
        raise AssertionError('GPU RNG and value normalization moments are required')
    for field in fields:
        assert_equal(states[0][field], states[1][field], field)
    full_rewards = raw_rewards(full)
    assert_equal(full_rewards, raw_rewards(resumed), 'full raw reward archive')
    assert_equal(full_rewards, np.asarray(states[1]['raw_rewards']), 'checkpoint raw reward archive')
    if full_rewards.shape[:2] != (6, workers):
        raise AssertionError(f'Incomplete raw reward archive {full_rewards.shape}')
    for filename in ('curve.csv', 'validation_curve.csv'):
        curves = []
        for run in (full, resumed):
            with (run / 'logs' / filename).open(encoding='utf-8-sig', newline='') as handle:
                rows = list(csv.DictReader(handle))
            if len(rows) != 2:
                raise AssertionError(f'{filename} length {len(rows)}')
            curves.append([{k: v for k, v in row.items() if not k.endswith('_seconds')} for row in rows])
        assert_equal(*curves, filename)
    rewards = [compare_trajectory(a, b) for a, b in zip(states[0]['envs'], states[1]['envs'])]
    if len(rewards) != workers:
        raise AssertionError('worker count')
    return dict(workers=workers, device='cuda' if gpu else 'cpu', steps=states[0]['steps'], compared_fields=fields,
                future_steps_per_worker=4, future_rewards=rewards,
                runs={name: str(path.relative_to(root)) for name, path in
                      [('full', full), ('prefix', prefix), ('resumed', resumed)]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--workers', nargs='+', type=int, default=[1, 2])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    result = []
    for workers in args.workers:
        result.append(compare(root, workers, args.gpu))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding='utf8')
        print(f'Exact resume passed with {workers} worker(s)', flush=True)


if __name__ == '__main__':
    main()
