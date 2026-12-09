import sys
import os
import random
import socket
import hashlib
from argparse import Namespace
from itertools import count
from functools import partial
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
try:
    import setproctitle
except Exception:
    setproctitle = None
import numpy as np
from pathlib import Path
import json
from config import get_config
from envs.env_wrappers import make_vec_env

def make_train_worker(all_args, rank):
    if all_args.action_space == 'continuous':
        from envs.env_continuous import ContinuousActionEnv as EnvCls
    else:
        from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv as EnvCls
    env = EnvCls()
    physical = all_args.action_space != 'continuous' and getattr(all_args, 'radio_model', 'legacy') in ('physical', 'paper')
    if hasattr(env, 'configure'):
        worker_args = Namespace(**(vars(all_args) | {'seed': all_args.seed + rank * 1000})) if physical else all_args
        env.configure(worker_args)
    if physical:
        env.env.resample_layout = True
        env.env.episode_limit = all_args.episode_length
    elif getattr(all_args, 'channel_file', None) and hasattr(env, 'load_channel'):
        try:
            env.load_channel(all_args.channel_file)
        except Exception as e:
            print(f'[WARN] load_channel failed on rank={rank}: {e}')
    env.seed(all_args.seed + rank * 1000)
    return env


def make_train_env(all_args):
    from utils.execution import rollout_backend
    workers = [partial(make_train_worker, all_args, rank) for rank in range(all_args.n_rollout_threads)]
    return make_vec_env(workers, rollout_backend(all_args))

def make_eval_env(all_args):

    def get_env_fn(rank):

        def init_env():
            if all_args.action_space == 'continuous':
                from envs.env_continuous import ContinuousActionEnv as EnvCls
            else:
                from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv as EnvCls
            env = EnvCls()
            if hasattr(env, 'configure'):
                env.configure(all_args)
            if getattr(all_args, 'channel_file', None) and hasattr(env, 'load_channel'):
                try:
                    env.load_channel(all_args.channel_file)
                except Exception as e:
                    print(f'[WARN] load_channel (eval) failed on rank={rank}: {e}')
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env
    return make_vec_env([get_env_fn(0)], 'dummy')

def parse_args(args, parser):
    parser.add_argument('--scenario_name', type=str, default='MyEnv', help='Which scenario to run on')
    parser.add_argument('--num_landmarks', type=int, default=3)
    parser.add_argument('--num_agents', type=int, default=30, help='number of players')
    all_args = parser.parse_known_args(args)[0]
    if bool(all_args.paper_actor_init) != bool(all_args.paper_actor_init_sha256):
        raise ValueError('Shared actor initialization requires a file and its registered SHA-256')
    if all_args.paper_actor_init and not all_args.paper_share_actor:
        raise ValueError('Actor-only initialization requires a shared paper actor')
    if all_args.paper_paired_group and not (
            0 < all_args.paper_paired_group <= all_args.num_agents and all_args.paper_share_actor
            and all_args.gamma == 0 and all_args.reward_mode == 'team_rate'
            and all_args.vec_env == 'dummy' and all_args.cluster_policy == 'dynamic'
            and not all_args.paper_peer_baseline):
        raise ValueError('Paired credit requires shared one-step team PPO with the dummy vector environment')
    if all_args.paper_motion_aux and not (0 < all_args.paper_motion_aux <= 1
            and all_args.paper_share_actor and all_args.paper_actor in ('transformer', 'track_mlp')
            and all_args.obs_frames >= 2):
        raise ValueError('Motion supervision requires a shared history actor and a weight in (0,1]')
    if all_args.paper_peer_baseline and not (all_args.paper_share_actor and all_args.gamma == 0
            and all_args.n_rollout_threads >= 2 and all_args.reward_mode == 'team_rate'):
        raise ValueError('Peer baseline requires shared paper PPO, team_rate, gamma=0 and parallel rollouts')
    if all_args.paper_share_actor:
        if not all_args.paper_actor or all_args.paper_update_backend == 'serial' or all_args.use_popart:
            raise ValueError('Shared paper actors require batched paper PPO and linear critics')
        if all_args.model_dir:
            raise ValueError('Use a matching full training checkpoint to continue a shared paper actor')
        all_args.paper_update_backend = 'batched'
    if all_args.paper_actor:
        if all_args.original_mappo or all_args.radio_model != 'paper':
            raise ValueError('paper_actor requires the paper radio model and its flat joint policy')
        all_args.share_policy = False
        all_args.use_centralized_V = True
        all_args.critic_dedup = False
        all_args.actor_backbone = all_args.critic_backbone = 'mlp'
        all_args.hidden_size = all_args.critic_hidden_size = 32
        all_args.use_ReLU = True
        all_args.actor_token_norm = all_args.use_feature_normalization = False
        all_args.use_recurrent_policy = all_args.use_naive_recurrent_policy = False
        all_args.actor_current_frame = False
        all_args.joint_action_head = 'flat'
        all_args.cluster_action_mode = 'topk'
        all_args.cluster_sizes = '2,3,4,5'
    return all_args

def main(args):
    import torch
    parser = get_config()
    all_args = parse_args(args, parser)
    if all_args.original_mappo:
        all_args.share_policy = False
        all_args.use_centralized_V = True
        all_args.critic_dedup = False
        all_args.actor_backbone = 'mlp'
        all_args.critic_backbone = 'mlp'
        all_args.actor_token_norm = False
        all_args.joint_action_head = 'paper_factorized'
        all_args.use_recurrent_policy = False
        all_args.use_naive_recurrent_policy = False
        print('[algorithm] original_mappo: independent UE actors, concatenated-state critics, factorized mode x cluster-size', flush=True)
    if all_args.action_space == 'discrete' and all_args.radio_model in ('physical', 'paper'):
        all_args.pathloss_model = 'classic'
    if not 0.0 <= all_args.backhaul_lo <= all_args.backhaul_hi:
        raise ValueError(f'Require 0 <= backhaul_lo <= backhaul_hi, got {all_args.backhaul_lo} and {all_args.backhaul_hi}')
    if all_args.save_training_state or all_args.resume_training_state:
        if (not all_args.share_policy and not all_args.paper_actor) or all_args.model_dir:
            raise ValueError('Training state requires shared MAPPO or independent paper policies without model_dir')
    rollout_size = all_args.episode_length * all_args.n_rollout_threads
    if all_args.episode_length <= 0 or all_args.n_rollout_threads <= 0 or all_args.num_env_steps < rollout_size:
        raise ValueError('Training must permit at least one complete rollout across all workers')
    if int(all_args.validation_interval_steps) <= 0:
        raise ValueError('validation_interval_steps must be positive')
    if int(all_args.validation_episodes) <= 0:
        raise ValueError('validation_episodes must be positive')
    if int(all_args.validation_horizon) < 0:
        raise ValueError('validation_horizon must be non-negative')
    if float(all_args.validation_plateau_relative_gain) < 0.0:
        raise ValueError('validation_plateau_relative_gain must be non-negative')
    if int(all_args.validation_window) < 3:
        raise ValueError('validation_window must be at least 3')
    if all_args.reward_mode == 'mean_se' and int(all_args.objective_horizon) != int(all_args.episode_length):
        raise ValueError(f'The time-averaged SE objective requires objective_horizon to equal episode_length; got {all_args.objective_horizon} and {all_args.episode_length}')
    if all_args.algorithm_name == 'rmappo':
        assert all_args.use_recurrent_policy or all_args.use_naive_recurrent_policy, 'check recurrent policy!'
    elif all_args.algorithm_name == 'mappo':
        assert all_args.use_recurrent_policy == False and all_args.use_naive_recurrent_policy == False, 'check recurrent policy!'
    else:
        raise NotImplementedError
    from utils.execution import resolve_device, rollout_backend
    device = resolve_device(all_args)
    all_args.policy_device_resolved = str(device)
    backend = rollout_backend(all_args)
    torch.set_num_threads(all_args.n_training_threads)
    if device.type == 'cuda' and all_args.cuda_deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    print(f'[execution] policy={device} radio={all_args.paper_radio_device} env={backend}', flush=True)
    project_root = Path(__file__).resolve().parent
    results_root = project_root / 'results'
    run_dir = results_root / all_args.env_name / all_args.scenario_name / all_args.algorithm_name / all_args.experiment_name
    os.makedirs(run_dir, exist_ok=True)
    existing = [int(path.name[3:]) for path in run_dir.glob('run*') if path.name[3:].isdigit()]
    for number in count(max(existing, default=0) + 1):
        candidate = run_dir / f'run{number}'
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        run_dir = candidate
        break
    print(f'[run_dir] {run_dir.as_posix()}', flush=True)
    source_paths = [project_root / name for name in ('train_main.py', 'config.py', 'evaluate_iicms.py')]
    for package in ('algorithms', 'envs', 'runner', 'utils'):
        source_paths.extend((project_root / package).rglob('*.py'))
    source_hashes = {path.relative_to(project_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sorted(source_paths)}
    with open(run_dir / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(vars(all_args), f, ensure_ascii=False, indent=2)
    with open(run_dir / 'source_sha256.json', 'w', encoding='utf-8') as f:
        json.dump(source_hashes, f, ensure_ascii=False, indent=2)
    try:
        if setproctitle is not None:
            setproctitle.setproctitle(f'{all_args.algorithm_name}-{all_args.env_name}-{all_args.experiment_name}@{all_args.user_name}')
    except Exception:
        pass
    random.seed(all_args.seed)
    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)
    np.random.seed(all_args.seed)
    envs = make_train_env(all_args)
    eval_envs = make_eval_env(all_args) if all_args.use_eval else None
    num_agents = all_args.num_agents
    worker_metadata = getattr(envs, 'worker_metadata', {})
    env0 = envs.envs[0] if hasattr(envs, 'envs') else None
    all_args.actor_token_dim = int(worker_metadata.get('obs_token_dim', getattr(env0, 'obs_token_dim', 1)))
    all_args.critic_token_dim = int(worker_metadata.get('obs_dim', getattr(env0, 'obs_dim', envs.observation_space[0].shape[0])))
    all_args.joint_num_modes = int(worker_metadata.get('joint_num_modes', getattr(env0, 'joint_num_modes', 3)))
    all_args.joint_num_sizes = int(worker_metadata.get('joint_num_sizes', getattr(env0, 'joint_num_sizes', 3)))
    all_args.joint_num_actions = int(envs.action_space[0].nvec[0])
    all_args.joint_valid_action_indices = list(worker_metadata.get('joint_action_indices', getattr(env0, 'joint_action_indices', list(range(all_args.joint_num_actions)))))
    all_args.joint_action_names = list(worker_metadata.get('joint_action_names', getattr(env0, 'joint_action_names', [])))
    all_args.joint_num_cluster_choices = int(worker_metadata.get('joint_num_cluster_choices', getattr(env0, 'joint_num_cluster_choices', 0)))
    all_args.joint_cluster_choice_ranks = list(worker_metadata.get('joint_cluster_choice_ranks', getattr(env0, 'joint_cluster_choice_ranks', [])))
    all_args.joint_cluster_choice_sizes = list(worker_metadata.get('joint_cluster_choice_sizes', getattr(env0, 'joint_cluster_choice_sizes', [])))
    all_args.joint_action_cluster_choice = list(worker_metadata.get('joint_action_cluster_choice', getattr(env0, 'joint_action_cluster_choice', [])))
    all_args.joint_num_ap_tokens = int(worker_metadata.get('joint_num_ap_tokens', getattr(env0, 'joint_num_ap_tokens', 0)))
    if len(all_args.joint_valid_action_indices) != all_args.joint_num_actions:
        raise ValueError(f'Joint action metadata mismatch: {all_args.joint_num_actions} actions vs {len(all_args.joint_valid_action_indices)} valid indices')
    with open(run_dir / 'config.json', 'w', encoding='utf-8') as f:
        json.dump({**vars(all_args), 'resolved_obs_dim': int(envs.observation_space[0].shape[0]), 'resolved_share_obs_dim': int(envs.share_observation_space[0].shape[0]), 'resolved_action_nvec': [int(v) for v in envs.action_space[0].nvec], 'resolved_joint_action_names': worker_metadata.get('joint_action_names', getattr(env0, 'joint_action_names', [])), 'resolved_joint_action_indices': list(all_args.joint_valid_action_indices), 'resolved_actor_token_dim': all_args.actor_token_dim, 'resolved_critic_token_dim': all_args.critic_token_dim}, f, ensure_ascii=False, indent=2)
    config = {'all_args': all_args, 'envs': envs, 'eval_envs': eval_envs, 'num_agents': num_agents, 'device': device, 'run_dir': run_dir}
    if all_args.share_policy:
        from runner.shared.env_runner import EnvRunner as Runner
    else:
        from runner.separated.env_runner import EnvRunner as Runner
    runner = Runner(config)
    try:
        runner.run()
        trained_steps = int(all_args.num_env_steps) // rollout_size * rollout_size
        (run_dir / 'train_completed.json').write_text(
            json.dumps({'environment_steps': trained_steps}, indent=2), encoding='utf-8',
        )
    finally:
        try:
            envs.close()
            if all_args.use_eval and eval_envs is not envs:
                eval_envs.close()
        finally:
            summary_path = Path(runner.log_dir) / 'summary.json' if hasattr(runner, 'log_dir') else run_dir / 'logs/summary.json'
            if hasattr(runner, 'writter'):
                try:
                    runner.writter.export_scalars_to_json(str(summary_path))
                    runner.writter.close()
                except Exception:
                    pass
if __name__ == '__main__':
    main(sys.argv[1:])
