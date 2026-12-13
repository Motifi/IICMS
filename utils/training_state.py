import csv
import json
import os
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from config import PEER_DEFAULTS


BUFFER_FIELDS = ('obs', 'share_obs', 'rnn_states', 'rnn_states_critic', 'masks',
                 'bad_masks', 'active_masks', 'available_actions')


def capture_rng_state(use_cuda):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if use_cuda else []}


def restore_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def atomic_torch_save(checkpoint, path):
    # Keep the last complete checkpoint when serialization or replacement fails.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+'.',
                                     suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open('wb') as stream:
            torch.save(checkpoint, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_state(runner, steps):
    policy = runner.policy
    norm = runner.trainer.value_normalizer
    checkpoint = {
        'raw_rewards': np.asarray(runner.raw_rewards),
        'steps': steps, 'config': vars(runner.all_args), 'envs': runner.envs.snapshot(),
        'actor': policy.actor.state_dict(), 'critic': policy.critic.state_dict(),
        'actor_optimizer': policy.actor_optimizer.state_dict(),
        'critic_optimizer': policy.critic_optimizer.state_dict(),
        'normalizer': norm.state_dict() if norm is not None else None,
        'buffer': {name: getattr(runner.buffer, name)[0] for name in BUFFER_FIELDS
                   if getattr(runner.buffer, name) is not None},
        **capture_rng_state(runner.device.type == 'cuda'),
        'next_validation_step': runner.next_validation_step,
    }
    path = Path(runner.save_dir) / 'training_state.pt'
    atomic_torch_save(checkpoint, path)


def inherit_history(runner, previous, steps):
    for path in (previous / 'models').glob('*_step_*.pt'):
        if int(path.stem.split('_')[-1]) <= steps:
            shutil.copyfile(path, Path(runner.save_dir) / path.name)
    for name in ('curve.csv', 'validation_curve.csv'):
        src = previous / 'logs' / name
        if src.exists():
            with src.open(encoding='utf-8-sig', newline='') as reader:
                rows = csv.DictReader(reader)
                with (Path(runner.log_dir) / name).open('w', encoding='utf-8-sig', newline='') as writer:
                    out = csv.DictWriter(writer, fieldnames=rows.fieldnames)
                    out.writeheader()
                    out.writerows(row for row in rows if int(row['environment_steps']) <= steps)
    for name, target, attr in [('validation_history.json', runner.validation_recorder, 'history'),
                               ('metrics_history.json', runner, 'metrics_history')]:
        src = previous / 'logs' / name
        if src.exists():
            rows = [r for r in json.loads(src.read_text(encoding='utf8')) if r['environment_steps'] <= steps]
            setattr(target, attr, rows)
            (Path(runner.log_dir) / name).write_text(json.dumps(rows, indent=2), encoding='utf8')


def validate_resume_config(runner, saved):
    ignored = {'experiment_name', 'save_training_state', 'resume_training_state', 'model_dir',
               'device', 'cuda', 'policy_device_resolved'}
    if not runner.use_linear_lr_decay:
        ignored.add('num_env_steps')
    # Old simulator snapshots predate peer CSI. They can resume only with the
    # original defaults, even if a new command line requests a different model.
    current = PEER_DEFAULTS | vars(runner.all_args)
    for key, value in (PEER_DEFAULTS | saved).items():
        if key not in ignored and (key not in current or current[key] != value):
            raise ValueError(f'Incompatible resume configuration: {key}')


def restore_state(runner):
    # Trusted local checkpoints contain complete simulators and their RNGs.
    path = Path(runner.all_args.resume_training_state).resolve()
    state = torch.load(path, map_location='cpu', weights_only=False)
    steps = state['steps']
    stride = runner.episode_length * runner.n_rollout_threads
    if steps % stride or steps > runner.num_env_steps:
        raise ValueError('Checkpoint must precede the target at a complete update boundary')
    # Older configs only stored a preference. The RNG payload records whether
    # CUDA actually participated in that training run.
    saved_backend = 'cuda' if state['cuda'] else 'cpu'
    if saved_backend != runner.device.type:
        raise ValueError(f'Exact resume requires the original policy device ({saved_backend})')
    validate_resume_config(runner, state['config'])
    if runner.all_args.use_valuenorm and not state.get('normalizer'):
        raise ValueError('Exact resume requires saved ValueNorm moments. This checkpoint has none.')
    for name in ('actor', 'critic', 'actor_optimizer', 'critic_optimizer'):
        getattr(runner.policy, name).load_state_dict(state[name])
    if state['normalizer'] is not None:
        runner.trainer.value_normalizer.load_state_dict(state['normalizer'])
    runner.raw_rewards = list(state['raw_rewards'])
    if len(runner.raw_rewards) * runner.n_rollout_threads != steps:
        raise ValueError('Incomplete raw reward prefix in training checkpoint')
    runner.envs.restore_snapshot(state['envs'])
    for name, first in state['buffer'].items():
        getattr(runner.buffer, name)[0] = first
    runner.next_validation_step = state['next_validation_step']
    inherit_history(runner, path.parent.parent, steps)
    restore_rng_state(state)
    if steps == runner.num_env_steps:
        runner.save(steps)
        if runner.all_args.save_training_state:
            save_state(runner, steps)
    if runner.validation_recorder.history:
        from utils.policy_evaluation import validation_plateau_report
        recorder = runner.validation_recorder
        report = validation_plateau_report(recorder.history, recorder.plateau_tolerance, recorder.window)
        recorder.report_path.write_text(json.dumps(report, indent=2), encoding='utf8')
    return steps // stride
