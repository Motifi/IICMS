import os
import numpy as np
from itertools import chain
import torch
from tensorboardX import SummaryWriter
import csv, time
from utils.separated_buffer import SeparatedReplayBuffer
from utils.util import update_linear_schedule
from utils.policy_evaluation import ValidationRecorder

def _t2n(x):
    return x.detach().cpu().numpy()

class Runner(object):

    def __init__(self, config):
        self.all_args = config['all_args']
        self.envs = config['envs']
        self.eval_envs = config['eval_envs']
        self.device = config['device']
        self.num_agents = config['num_agents']
        self.run_dir = config['run_dir']
        self.env_name = self.all_args.env_name
        self.algorithm_name = self.all_args.algorithm_name
        self.experiment_name = self.all_args.experiment_name
        self.use_centralized_V = self.all_args.use_centralized_V
        self.use_obs_instead_of_state = self.all_args.use_obs_instead_of_state
        self.num_env_steps = self.all_args.num_env_steps
        self.episode_length = self.all_args.episode_length
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads
        self.use_linear_lr_decay = self.all_args.use_linear_lr_decay
        self.hidden_size = self.all_args.hidden_size
        self.use_render = self.all_args.use_render
        self.recurrent_N = self.all_args.recurrent_N
        self.save_interval = self.all_args.save_interval
        self.use_eval = self.all_args.use_eval
        self.validation_interval_steps = int(self.all_args.validation_interval_steps)
        self.validation_episodes = int(self.all_args.validation_episodes)
        self.validation_seed_start = int(self.all_args.validation_seed_start)
        self.validation_horizon = int(self.all_args.validation_horizon) or int(self.episode_length)
        self.log_interval = self.all_args.log_interval
        self.model_dir = self.all_args.model_dir
        self.log_dir = str(self.run_dir / 'logs')
        os.makedirs(self.log_dir, exist_ok=True)
        self.writter = SummaryWriter(self.log_dir)
        self.save_dir = str(self.run_dir / 'models')
        os.makedirs(self.save_dir, exist_ok=True)
        self.next_validation_step = self.validation_interval_steps
        self.validation_recorder = ValidationRecorder(self.run_dir, float(self.all_args.validation_plateau_relative_gain), int(self.all_args.validation_window))
        self._csv_path = os.path.join(self.log_dir, 'progress.csv')
        if not os.path.exists(self._csv_path):
            with open(self._csv_path, 'w', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow(['time', 'total_steps', 'episode', 'agent', 'key', 'value'])
        self.imageio = None
        if self.use_render or getattr(self.all_args, 'save_gifs', False):
            try:
                import imageio
                self.imageio = imageio
            except Exception:
                self.imageio = None
            self.gif_dir = str(self.run_dir / 'gifs')
            os.makedirs(self.gif_dir, exist_ok=True)
        from algorithms.algorithm.r_mappo import RMAPPO as TrainAlgo
        from algorithms.algorithm.rMAPPOPolicy import RMAPPOPolicy as Policy
        self.policy = []
        for agent_id in range(self.num_agents):
            share_observation_space = self.envs.share_observation_space[agent_id] if self.use_centralized_V else self.envs.observation_space[agent_id]
            po = Policy(self.all_args, self.envs.observation_space[agent_id], share_observation_space, self.envs.action_space[agent_id], device=self.device)
            self.policy.append(po)
        if getattr(self.all_args, 'paper_share_actor', False):
            if getattr(self.all_args, 'paper_actor_init', None) and not self.all_args.resume_training_state:
                import hashlib
                from pathlib import Path
                path = Path(self.all_args.paper_actor_init)
                if hashlib.sha256(path.read_bytes()).hexdigest() != self.all_args.paper_actor_init_sha256:
                    raise ValueError('Initial actor weights differ from their registered digest')
                self.policy[0].actor.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
            initial_actor = self.policy[0].actor.state_dict()
            for policy in self.policy[1:]:
                policy.actor.load_state_dict(initial_actor)
        print('[model-original-mappo] independent_agents=%d actor=%s(%d params/agent) critic=%s(%d params/agent)' % (self.num_agents, self.policy[0].actor.backbone_name, self.policy[0].actor.num_params(), self.policy[0].critic.backbone_name, self.policy[0].critic.num_params()), flush=True)
        if self.model_dir is not None:
            self.restore()
        self.trainer = []
        self.buffer = []
        for agent_id in range(self.num_agents):
            tr = TrainAlgo(self.all_args, self.policy[agent_id], device=self.device)
            share_observation_space = self.envs.share_observation_space[agent_id] if self.use_centralized_V else self.envs.observation_space[agent_id]
            central = self.buffer[0].share_obs if self.buffer and self.use_centralized_V else None
            bu = SeparatedReplayBuffer(self.all_args, self.envs.observation_space[agent_id], share_observation_space,
                                       self.envs.action_space[agent_id], central_storage=central)
            self.buffer.append(bu)
            self.trainer.append(tr)

    def run(self):
        raise NotImplementedError

    def warmup(self):
        raise NotImplementedError

    def collect(self, step):
        raise NotImplementedError

    def insert(self, data):
        raise NotImplementedError

    @torch.no_grad()
    def compute(self):
        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_rollout()
            next_value = self.trainer[agent_id].policy.get_values(self.buffer[agent_id].share_obs[-1], self.buffer[agent_id].rnn_states_critic[-1], self.buffer[agent_id].masks[-1])
            next_value = _t2n(next_value)
            self.buffer[agent_id].compute_returns(next_value, self.trainer[agent_id].value_normalizer)

    def train(self):
        backend = getattr(self.all_args, 'paper_update_backend', 'auto')
        batched = (getattr(self.all_args, 'paper_actor', None) and not self.all_args.use_popart
                   and hasattr(torch, 'func') and hasattr(torch, '_foreach_copy_')
                   and all(b.available_actions is None for b in self.buffer))
        if backend == 'batched' and not batched:
            raise ValueError('Batched PPO requires torch.func and paper policies with flat unmasked actions and a linear critic')
        if batched and backend != 'serial':
            from algorithms.algorithm.paper_batched_ppo import IncompatibleAdamState, train_paper_batch
            for trainer in self.trainer:
                trainer.prep_training()
            # All optimization happens on separate stacked parameters before writeback.
            # On allocation failure restore the CPU permutation RNG and retry serially.
            rng = torch.get_rng_state()
            try:
                infos = train_paper_batch(self.trainer, self.buffer, shared_central=self.use_centralized_V,
                                          share_actor=getattr(self.all_args, 'paper_share_actor', False),
                                          peer_baseline=getattr(self.all_args, 'paper_peer_baseline', False),
                                          motion_aux=getattr(self.all_args, 'paper_motion_aux', 0.0),
                                          paired_credit=getattr(self, 'paired_credit', None))
            except (torch.cuda.OutOfMemoryError, IncompatibleAdamState) as error:
                if backend != 'auto':
                    raise
                torch.set_rng_state(rng)
                print(f'[PPO] retrying serial UE updates: {error}', flush=True)
            else:
                for buffer in self.buffer:
                    buffer.after_update()
                return infos
        train_infos = []
        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_training()
            train_info = self.trainer[agent_id].train(self.buffer[agent_id])
            train_infos.append(train_info)
        # All critics must finish reading the shared first row before it rolls over.
        for buffer in self.buffer:
            buffer.after_update()
        return train_infos

    def save(self):
        for agent_id in range(self.num_agents):
            policy_actor = self.trainer[agent_id].policy.actor
            torch.save(policy_actor.state_dict(), str(self.save_dir) + '/actor_agent' + str(agent_id) + '.pt')
            policy_critic = self.trainer[agent_id].policy.critic
            torch.save(policy_critic.state_dict(), str(self.save_dir) + '/critic_agent' + str(agent_id) + '.pt')

    def restore(self):
        for agent_id in range(self.num_agents):
            actor = torch.load(os.path.join(self.model_dir, f'actor_agent{agent_id}.pt'), map_location=self.device)
            critic = torch.load(os.path.join(self.model_dir, f'critic_agent{agent_id}.pt'), map_location=self.device)
            self.policy[agent_id].actor.load_state_dict(actor)
            self.policy[agent_id].critic.load_state_dict(critic)

    def log_train(self, train_infos, total_num_steps):
        now = time.time()
        with open(self._csv_path, 'a', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            for agent_id, info in enumerate(train_infos):
                for key, value in info.items():
                    self.writter.add_scalar(f'agent{agent_id}/{key}', value, total_num_steps)
                    writer.writerow([f'{now:.3f}', total_num_steps, '', agent_id, key, value])

    def log_env(self, env_infos, total_num_steps):
        now = time.time()
        for (k, v) in env_infos.items():
            if len(v) > 0:
                self.writter.add_scalar(k, np.mean(v), total_num_steps)
                with open(self._csv_path, 'a', newline='', encoding='utf-8') as f:
                    csv.writer(f).writerow([f'{now:.3f}', total_num_steps, '', -1, k, float(np.mean(v))])

    def should_validate(self, total_num_steps, final=False):
        if not self.use_eval:
            return False
        if final or total_num_steps >= self.next_validation_step:
            while self.next_validation_step <= total_num_steps:
                self.next_validation_step += self.validation_interval_steps
            return True
        return False

    def log_validation(self, metrics, total_num_steps):
        (row, report) = self.validation_recorder.append(total_num_steps, metrics)
        for key in ('system_se_bps_hz', 'sum_rate_mbps', 'p05_rate_mbps', 'qos_violation_rate', 'overload_ratio'):
            self.writter.add_scalar(f'validation/{key}', float(metrics.get(key, 0.0)), total_num_steps)
        print('VALIDATE-ORIG %d | steps=%d | episodes=%d | rate=%.2f Mbps | P05=%.2f Mbps | QoS=%.4f | plateau=%s | slope/100k=%.4f%%' % (row['validation_index'], total_num_steps, row['episodes'], row['sum_rate_mbps'], row['p05_rate_mbps'], row['qos_violation_rate'], report.get('plateau_detected', False), 100.0 * float(report.get('slope_relative_per_100k', 0.0))), flush=True)
        return (row, report)
