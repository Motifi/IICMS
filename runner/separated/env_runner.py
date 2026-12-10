import time
import os
import csv
import json
import numpy as np
import torch
try:
    import scipy.io as sio
except Exception:
    sio = None
from utils.paper_training_state import restore_paper_state, save_paper_state
from utils.paper_inference import PaperInference
from utils.util import update_linear_schedule
from runner.separated.base_runner import Runner
from envs.env_wrappers import summarize_env_infos
from utils.policy_evaluation import SeparatePolicyActor, evaluate_episodes

def _t2n(x):
    return x.detach().cpu().numpy()

class EnvRunner(Runner):

    def __init__(self, config):
        super(EnvRunner, self).__init__(config)
        self.paper_inference = None

    def run(self):
        self.raw_rewards = []
        self.metrics_history = []
        first_episode = restore_paper_state(self) if self.all_args.resume_training_state else 0
        if not first_episode:
            self.warmup()
        start = time.time()
        restored_steps = first_episode * self.episode_length * self.n_rollout_threads
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads
        curve_path = os.path.join(str(self.run_dir), 'logs', 'curve.csv')
        last_progress = 0.0
        print('[train-original-mappo] updates=%d rollout_envs=%d steps/update=%d target_env_steps=%d' % (episodes, self.n_rollout_threads, self.episode_length * self.n_rollout_threads, self.num_env_steps), flush=True)
        if first_episode == episodes:
            self.save()
            if self.all_args.save_training_state:
                save_paper_state(self, episodes * self.episode_length * self.n_rollout_threads)
        for episode in range(first_episode, episodes):
            rollout_start = time.perf_counter()
            episode_metrics = []
            paired = None
            if getattr(self.all_args, 'paper_paired_group', 0):
                from algorithms.algorithm.paper_paired_credit import PairedRollout
                paired = PairedRollout(self.envs, self.all_args.paper_paired_group,
                                       self.episode_length, self.all_args.seed, episode)
            if self.use_linear_lr_decay:
                for agent_id in range(self.num_agents):
                    self.trainer[agent_id].policy.lr_decay(episode, episodes)
            for step in range(self.episode_length):
                (values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env) = self.collect(step)
                if paired is not None:
                    reference = paired.reference_step(actions_env)
                if hasattr(self.envs, 'step_compact'):
                    (obs, rewards, dones, infos) = self.envs.step_compact(actions_env)
                    step_metrics = infos if isinstance(infos, dict) else summarize_env_infos(infos)
                else:
                    (obs, rewards, dones, infos) = self.envs.step(actions_env)
                    step_metrics = summarize_env_infos(infos)
                episode_metrics.append(step_metrics)
                if paired is not None:
                    paired.record(step, reference, rewards, dones)
                self.raw_rewards.append(rewards)
                data = (obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic)
                self.insert(data)
            rollout_seconds = time.perf_counter() - rollout_start
            update_start = time.perf_counter()
            self.paired_credit = paired.credit if paired is not None else None
            self.compute()
            train_infos = self.train()
            update_seconds = time.perf_counter() - update_start
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads
            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save()
            if episode_metrics:
                averaged_metrics = {key: float(np.mean([metric[key] for metric in episode_metrics])) for key in episode_metrics[0]}
            else:
                averaged_metrics = {}
            curve_row = {'episode': int(episode + 1), 'environment_steps': int(total_num_steps), 'rollout_seconds': rollout_seconds, 'update_seconds': update_seconds, **averaged_metrics}
            write_header = not os.path.exists(curve_path)
            with open(curve_path, 'a', newline='', encoding='utf-8-sig') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(curve_row.keys()))
                if write_header:
                    writer.writeheader()
                writer.writerow(curve_row)
            self.metrics_history.append(curve_row)
            with open(os.path.join(str(self.run_dir), 'logs', 'metrics_history.json'), 'w', encoding='utf-8') as stream:
                json.dump(self.metrics_history, stream, ensure_ascii=False, indent=2)
            now = time.time()
            if now - last_progress >= 5.0 or episode == episodes - 1:
                elapsed = max(now - start, 1e-09)
                fps = (total_num_steps - restored_steps) / elapsed
                remaining = max(0, self.num_env_steps - total_num_steps)
                eta_s = int(remaining / max(fps, 1e-09))
                print('TRAIN-ORIG %d/%d | steps=%d/%d | FPS=%.1f | ETA=%02d:%02d:%02d | rate=%.2f Mbps | SE=%.2f | QoS=%.3f | JT/CB/NC=%.2f/%.2f/%.2f' % (episode + 1, episodes, total_num_steps, self.num_env_steps, fps, eta_s // 3600, eta_s % 3600 // 60, eta_s % 60, averaged_metrics.get('sum_rate_mbps', 0.0), averaged_metrics.get('system_sum_se_bps_hz', 0.0), averaged_metrics.get('qos_violation_rate', 0.0), averaged_metrics.get('mode_jt', 0.0), averaged_metrics.get('mode_cb', 0.0), averaged_metrics.get('mode_nc', 0.0)), flush=True)
                last_progress = now
            if episode % self.log_interval == 0:
                end = time.time()
                print(f'\n Scenario {self.all_args.scenario_name} Algo {self.algorithm_name} Exp {self.experiment_name} updates {episode}/{episodes}, total timesteps {total_num_steps}/{self.num_env_steps}, FPS {int((total_num_steps - restored_steps) / (end - start))}.\n')
                for agent_id in range(self.num_agents):
                    train_infos[agent_id].update({'average_episode_rewards': float(np.mean(self.buffer[agent_id].rewards) * self.episode_length)})
                self.log_train(train_infos, total_num_steps)
            if self.should_validate(total_num_steps, final=episode == episodes - 1):
                self.eval(total_num_steps)
            if self.all_args.save_training_state and (episode % self.save_interval == 0 or episode == episodes - 1):
                save_paper_state(self, total_num_steps)
        if sio is not None:
            mat_path = os.path.join(str(self.run_dir), 'reward_proposed.mat')
            sio.savemat(mat_path, {'reward_proposed': self.raw_rewards})
        else:
            np.save(os.path.join(str(self.run_dir), 'reward_proposed.npy'), np.asarray(self.raw_rewards))

    def warmup(self):
        obs = self.envs.reset()
        central = obs.reshape(self.n_rollout_threads, -1)
        for agent_id, buffer in enumerate(self.buffer):
            if buffer.owns_central_storage:
                buffer.share_obs[0] = central if self.use_centralized_V else obs[:, agent_id]
            buffer.obs[0] = obs[:, agent_id]

    @torch.no_grad()
    def collect(self, step):
        if step == 0:
            # Optimizers and checkpoints own the live modules. Refresh snapshots
            # at the start of each rollout, after the preceding PPO update.
            for trainer in self.trainer:
                trainer.prep_rollout()
            self.paper_inference = PaperInference.from_policies(self.policy, include_critics=True)
        if self.paper_inference is not None:
            obs = np.stack([b.obs[step] for b in self.buffer])
            central = self.buffer[0].share_obs[step] if self.use_centralized_V else obs
            values, actions, logp = self.paper_inference.collect(obs, central, self.use_centralized_V)
            count = int(self.envs.action_space[0].nvec[0])
            encoded = np.eye(count, dtype=np.float32)[actions[..., 0]]
            states = np.stack([b.rnn_states[step] for b in self.buffer], axis=1)
            critic_states = np.stack([b.rnn_states_critic[step] for b in self.buffer], axis=1)
            return values, actions, logp, states, critic_states, encoded
        values = []
        actions = []
        temp_actions_env = []
        action_log_probs = []
        rnn_states = []
        rnn_states_critic = []
        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_rollout()
            (value, action, action_log_prob, rnn_state, rnn_state_critic) = self.trainer[agent_id].policy.get_actions(self.buffer[agent_id].share_obs[step], self.buffer[agent_id].obs[step], self.buffer[agent_id].rnn_states[step], self.buffer[agent_id].rnn_states_critic[step], self.buffer[agent_id].masks[step])
            values.append(_t2n(value))
            action = _t2n(action)
            if self.envs.action_space[agent_id].__class__.__name__ == 'MultiDiscrete':
                for i in range(self.envs.action_space[agent_id].nvec.size):
                    uc_action_env = np.eye(self.envs.action_space[agent_id].nvec[i])[action[:, i]]
                    if i == 0:
                        action_env = uc_action_env
                    else:
                        action_env = np.concatenate((action_env, uc_action_env), axis=1)
            elif self.envs.action_space[agent_id].__class__.__name__ == 'Discrete':
                action_env = np.squeeze(np.eye(self.envs.action_space[agent_id].n)[action], 1)
            else:
                action_env = action
            actions.append(action)
            temp_actions_env.append(action_env)
            action_log_probs.append(_t2n(action_log_prob))
            rnn_states.append(_t2n(rnn_state))
            rnn_states_critic.append(_t2n(rnn_state_critic))
        actions_env = []
        for i in range(self.n_rollout_threads):
            one_hot_action_env = []
            for temp_action_env in temp_actions_env:
                one_hot_action_env.append(temp_action_env[i])
            actions_env.append(one_hot_action_env)
        values = np.array(values).transpose(1, 0, 2)
        actions = np.array(actions).transpose(1, 0, 2)
        action_log_probs = np.array(action_log_probs).transpose(1, 0, 2)
        rnn_states = np.array(rnn_states).transpose(1, 0, 2, 3)
        rnn_states_critic = np.array(rnn_states_critic).transpose(1, 0, 2, 3)
        return (values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env)

    @torch.no_grad()
    def compute(self):
        if self.paper_inference is None:
            return super().compute()
        central = self.buffer[0].share_obs[-1] if self.use_centralized_V else np.stack(
            [b.share_obs[-1] for b in self.buffer])
        next_values = self.paper_inference.values(central, self.use_centralized_V).cpu().numpy()
        for b, trainer, value in zip(self.buffer, self.trainer, next_values):
            b.compute_returns(value, trainer.value_normalizer)

    def insert(self, data):
        (obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic) = data
        rnn_states[dones == True] = np.zeros(((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic[dones == True] = np.zeros(((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)
        central = obs.reshape(self.n_rollout_threads, -1)
        for agent_id in range(self.num_agents):
            local = obs[:, agent_id]
            self.buffer[agent_id].insert(central if self.use_centralized_V else local, local,
                                         rnn_states[:, agent_id], rnn_states_critic[:, agent_id],
                                         actions[:, agent_id], action_log_probs[:, agent_id],
                                         values[:, agent_id], rewards[:, agent_id], masks[:, agent_id])

    def eval(self, total_num_steps):
        if self.eval_envs is None or not self.eval_envs.envs:
            raise RuntimeError('Training validation requires an evaluation environment')
        for policy in self.policy:
            policy.actor.eval()
            policy.critic.eval()
        eval_env = self.eval_envs.envs[0]
        seeds = [self.validation_seed_start + index for index in range(self.validation_episodes)]
        metrics = evaluate_episodes(eval_env, self.all_args, seeds, self.validation_horizon, SeparatePolicyActor(self.policy, self.device, self.num_agents))
        return self.log_validation(metrics, total_num_steps)

    @torch.no_grad()
    def render(self):
        all_frames = []
        for episode in range(self.all_args.render_episodes):
            episode_rewards = []
            obs = self.envs.reset()
            if self.all_args.save_gifs:
                image = self.envs.render('rgb_array')[0][0]
                all_frames.append(image)
            rnn_states = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
            masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
            for step in range(self.episode_length):
                calc_start = time.time()
                temp_actions_env = []
                for agent_id in range(self.num_agents):
                    if not self.use_centralized_V:
                        share_obs = np.array(list(obs[:, agent_id]))
                    self.trainer[agent_id].prep_rollout()
                    (action, rnn_state) = self.trainer[agent_id].policy.act(np.array(list(obs[:, agent_id])), rnn_states[:, agent_id], masks[:, agent_id], deterministic=True)
                    action = action.detach().cpu().numpy()
                    if self.envs.action_space[agent_id].__class__.__name__ == 'MultiDiscrete':
                        space = self.envs.action_space[agent_id]
                        if hasattr(space, 'nvec'):
                            nvec = np.asarray(space.nvec, dtype=int)
                            for i in range(nvec.size):
                                n_i = int(nvec[i])
                                one = np.eye(n_i)[action[:, i]]
                                if i == 0:
                                    action_env = one
                                else:
                                    action_env = np.concatenate((action_env, one), axis=1)
                        else:
                            k = space.shape if isinstance(space.shape, int) else int(space.shape[0])
                            for i in range(k):
                                n_i = int(space.high[i] + 1)
                                one = np.eye(n_i)[action[:, i]]
                                if i == 0:
                                    action_env = one
                                else:
                                    action_env = np.concatenate((action_env, one), axis=1)
                    elif self.envs.action_space[agent_id].__class__.__name__ == 'Discrete':
                        action_env = np.squeeze(np.eye(self.envs.action_space[agent_id].n)[action], 1)
                    else:
                        raise NotImplementedError
                    temp_actions_env.append(action_env)
                    rnn_states[:, agent_id] = _t2n(rnn_state)
                actions_env = []
                for i in range(self.n_rollout_threads):
                    one_hot_action_env = []
                    for temp_action_env in temp_actions_env:
                        one_hot_action_env.append(temp_action_env[i])
                    actions_env.append(one_hot_action_env)
                (obs, rewards, dones, infos) = self.envs.step(actions_env)
                episode_rewards.append(rewards)
                rnn_states[dones == True] = np.zeros(((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
                masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
                masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)
                if self.all_args.save_gifs:
                    image = self.envs.render('rgb_array')[0][0]
                    all_frames.append(image)
                    calc_end = time.time()
                    elapsed = calc_end - calc_start
                    if elapsed < self.all_args.ifi:
                        time.sleep(self.all_args.ifi - elapsed)
            episode_rewards = np.array(episode_rewards)
            for agent_id in range(self.num_agents):
                average_episode_rewards = np.mean(np.sum(episode_rewards[:, :, agent_id], axis=0))
                print('eval average episode rewards of agent%i: ' % agent_id + str(average_episode_rewards))
        if self.all_args.save_gifs and getattr(self, 'imageio', None) is not None:
            if not os.path.exists(self.gif_dir):
                os.makedirs(self.gif_dir, exist_ok=True)
            self.imageio.mimsave(os.path.join(self.gif_dir, 'render.gif'), all_frames, duration=self.all_args.ifi)
