"""Self-contained checkpoints captured after a full independent-policy MAPPO update."""
import json
from pathlib import Path

import numpy as np
import torch

from utils.training_state import BUFFER_FIELDS, atomic_torch_save, capture_rng_state, restore_rng_state


FORMAT = 'paper-independent-mappo-v1'
LOG_FILES = ('curve.csv', 'metrics_history.json', 'progress.csv', 'validation_curve.csv',
             'validation_history.json', 'validation_convergence.json')
MODEL_FIELDS = ('actor', 'critic', 'actor_optimizer', 'critic_optimizer')


def save_paper_state(runner, steps):
    agents = []
    for policy, trainer, buffer in zip(runner.policy, runner.trainer, runner.buffer):
        if buffer.step != 0:
            raise ValueError('Independent policies must checkpoint at a complete rollout boundary')
        record = {key: getattr(policy, key).state_dict() for key in MODEL_FIELDS}
        record['normalizer'] = trainer.value_normalizer.state_dict() if trainer.value_normalizer is not None else None
        record['buffer'] = {key: getattr(buffer, key)[0] for key in BUFFER_FIELDS if getattr(buffer, key) is not None}
        agents.append(record)
    log_dir = Path(runner.log_dir)
    logs = {name: (log_dir / name).read_bytes() for name in LOG_FILES if (log_dir / name).exists()}
    use_cuda = runner.device.type == 'cuda' or runner.all_args.paper_radio_device == 'cuda'
    state = {
        'format': FORMAT, 'steps': steps, 'config': vars(runner.all_args),
        'policy_device': str(runner.device), 'agents': agents,
        'envs': runner.envs.snapshot(), 'eval_envs': runner.eval_envs.snapshot() if runner.eval_envs else None,
        'next_validation_step': runner.next_validation_step, 'logs': logs,
        'raw_rewards': np.asarray(runner.raw_rewards), 'rng': capture_rng_state(use_cuda),
    }
    atomic_torch_save(state, Path(runner.save_dir) / 'training_state.pt')


def restore_paper_state(runner):
    state = torch.load(runner.all_args.resume_training_state, map_location='cpu', weights_only=False)
    if state.get('format') != FORMAT:
        raise ValueError(f'Independent paper policies require a {FORMAT} checkpoint')
    steps = state['steps']
    stride = runner.episode_length * runner.n_rollout_threads
    if steps <= 0 or steps % stride or steps > runner.num_env_steps:
        raise ValueError('Checkpoint step must be a complete update within the target budget')
    if state['policy_device'] != str(runner.device):
        raise ValueError(f"Exact resume requires the saved policy device {state['policy_device']}")
    ignored = {'experiment_name', 'save_training_state', 'resume_training_state', 'model_dir',
               'device', 'cuda', 'policy_device_resolved'}
    if not runner.use_linear_lr_decay:
        ignored.add('num_env_steps')
    current = vars(runner.all_args)
    if 'paper_peer_baseline' in current:
        state['config'].setdefault('paper_peer_baseline', 0)
    if 'paper_motion_aux' in current:
        state['config'].setdefault('paper_motion_aux', 0.0)
    if 'paper_paired_group' in current:
        state['config'].setdefault('paper_paired_group', 0)
    for key in ('paper_actor_init', 'paper_actor_init_sha256'):
        if key in current:
            state['config'].setdefault(key, None)
    for key in (set(current) | set(state['config'])) - ignored:
        if key not in current or key not in state['config'] or current[key] != state['config'][key]:
            raise ValueError(f'Incompatible independent-policy checkpoint option: {key}')
    if len(state['agents']) != runner.num_agents:
        raise ValueError('Incomplete per-UE optimizer/model state')
    expected_shape = (steps // runner.n_rollout_threads, runner.n_rollout_threads, runner.num_agents, 1)
    if state['raw_rewards'].shape != expected_shape:
        raise ValueError('Incomplete independent-policy reward history')
    for policy, trainer, buffer, saved in zip(runner.policy, runner.trainer, runner.buffer, state['agents']):
        for key in MODEL_FIELDS:
            getattr(policy, key).load_state_dict(saved[key])
        normalizer = trainer.value_normalizer
        if (normalizer is None) != (saved['normalizer'] is None):
            raise ValueError('Incompatible per-UE value normalization state')
        if normalizer is not None:
            normalizer.load_state_dict(saved['normalizer'])
        for key in BUFFER_FIELDS:
            field = getattr(buffer, key)
            if field is not None:
                field[0] = saved['buffer'][key]
    runner.envs.restore_snapshot(state['envs'])
    if runner.eval_envs is not None:
        runner.eval_envs.restore_snapshot(state['eval_envs'])
    runner.raw_rewards = list(state['raw_rewards'])
    runner.next_validation_step = state['next_validation_step']
    logs = state['logs']
    for name in LOG_FILES:
        if name in logs:
            (Path(runner.log_dir) / name).write_bytes(logs[name])
    runner.metrics_history = json.loads(logs['metrics_history.json'])
    runner.validation_recorder.history = json.loads(logs.get('validation_history.json', b'[]'))
    restore_rng_state(state['rng'])
    return steps // stride
