import os
import numpy as np
import torch
from tensorboardX import SummaryWriter
from utils.shared_buffer import SharedReplayBuffer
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
        if config.__contains__('render_envs'):
            self.render_envs = config['render_envs']
        self.env_name = self.all_args.env_name
        self.algorithm_name = self.all_args.algorithm_name
        self.experiment_name = self.all_args.experiment_name
        self.use_centralized_V = self.all_args.use_centralized_V
        self.critic_dedup = bool(self.use_centralized_V and getattr(self.all_args, 'critic_dedup', False))
        self.use_obs_instead_of_state = self.all_args.use_obs_instead_of_state
        self.num_env_steps = self.all_args.num_env_steps
        self.episode_length = self.all_args.episode_length
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads
        self.n_render_rollout_threads = self.all_args.n_render_rollout_threads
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
        self.run_dir = config['run_dir']
        self.log_dir = str(self.run_dir / 'logs')
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        self.writter = SummaryWriter(self.log_dir)
        self.save_dir = str(self.run_dir / 'models')
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        self.next_validation_step = self.validation_interval_steps
        self.validation_recorder = ValidationRecorder(self.run_dir, float(self.all_args.validation_plateau_relative_gain), int(self.all_args.validation_window))
        from algorithms.algorithm.r_mappo import RMAPPO as TrainAlgo
        from algorithms.algorithm.rMAPPOPolicy import RMAPPOPolicy as Policy
        share_observation_space = self.envs.share_observation_space[0] if self.use_centralized_V else self.envs.observation_space[0]
        worker_metadata = getattr(self.envs, 'worker_metadata', {})
        env0 = self.envs.envs[0] if hasattr(self.envs, 'envs') else None
        self.all_args.actor_token_dim = int(worker_metadata.get('obs_token_dim', getattr(env0, 'obs_token_dim', 1)))
        self.all_args.critic_token_dim = int(worker_metadata.get('obs_dim', getattr(env0, 'obs_dim', self.envs.observation_space[0].shape[0])))
        self.policy = Policy(self.all_args, self.envs.observation_space[0], share_observation_space, self.envs.action_space[0], device=self.device)
        print('[model] actor=%s(%d params) critic=%s(%d params) actor_tokens/obs=%d token_dim=%d' % (self.policy.actor.backbone_name, self.policy.actor.num_params(), self.policy.critic.backbone_name, self.policy.critic.num_params(), int(self.envs.observation_space[0].shape[0]) // max(1, int(self.all_args.actor_token_dim)), int(self.all_args.actor_token_dim)))
        if self.model_dir is not None:
            self.restore()
        self.trainer = TrainAlgo(self.all_args, self.policy, device=self.device)
        self.buffer = SharedReplayBuffer(self.all_args, self.num_agents, self.envs.observation_space[0], share_observation_space, self.envs.action_space[0])
        print('[buffer] critic_dedup=%s share_obs_shape=%s size=%.1f MiB' % (self.buffer.critic_dedup, tuple(self.buffer.share_obs.shape), self.buffer.share_obs.nbytes / 1024.0 ** 2), flush=True)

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
        self.trainer.prep_rollout()
        critic_rnn_states = self.buffer.rnn_states_critic[-1]
        if self.critic_dedup:
            critic_rnn_states = critic_rnn_states[:, :1]
        next_values = self.trainer.policy.get_values(np.concatenate(self.buffer.share_obs[-1]), np.concatenate(critic_rnn_states), np.concatenate(self.buffer.masks[-1]))
        next_values = np.array(np.split(_t2n(next_values), self.n_rollout_threads))
        if self.critic_dedup:
            next_values = np.repeat(next_values, self.num_agents, axis=1)
        self.buffer.compute_returns(next_values, self.trainer.value_normalizer)

    def train(self):
        self.trainer.prep_training()
        train_infos = self.trainer.train(self.buffer)
        self.buffer.after_update()
        return train_infos

    def save(self, total_num_steps=None):
        policy_actor = self.trainer.policy.actor
        torch.save(policy_actor.state_dict(), str(self.save_dir) + '/actor.pt')
        policy_critic = self.trainer.policy.critic
        torch.save(policy_critic.state_dict(), str(self.save_dir) + '/critic.pt')
        if bool(getattr(self.all_args, 'save_checkpoint_snapshots', False)) and total_num_steps is not None:
            step = int(total_num_steps)
            torch.save(policy_actor.state_dict(), str(self.save_dir) + f'/actor_step_{step:08d}.pt')
            torch.save(policy_critic.state_dict(), str(self.save_dir) + f'/critic_step_{step:08d}.pt')

    def restore(self):
        policy_actor_state_dict = torch.load(str(self.model_dir) + '/actor.pt', map_location=self.device)
        self.policy.actor.load_state_dict(policy_actor_state_dict)
        if not self.all_args.use_render:
            policy_critic_state_dict = torch.load(str(self.model_dir) + '/critic.pt', map_location=self.device)
            self.policy.critic.load_state_dict(policy_critic_state_dict)

    def log_train(self, train_infos, total_num_steps):
        for (k, v) in train_infos.items():
            self.writter.add_scalars(k, {k: v}, total_num_steps)

    def log_env(self, env_infos, total_num_steps):
        for (k, v) in env_infos.items():
            if len(v) > 0:
                self.writter.add_scalars(k, {k: np.mean(v)}, total_num_steps)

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
        self.writter.add_scalar('validation/slope_relative_per_100k', float(report.get('slope_relative_per_100k', 0.0)), total_num_steps)
        print('VALIDATE %d | steps=%d | episodes=%d | rate=%.2f Mbps | P05=%.2f Mbps | QoS=%.4f | plateau=%s | slope/100k=%.4f%%' % (row['validation_index'], total_num_steps, row['episodes'], row['sum_rate_mbps'], row['p05_rate_mbps'], row['qos_violation_rate'], report.get('plateau_detected', False), 100.0 * float(report.get('slope_relative_per_100k', 0.0))), flush=True)
        return (row, report)
