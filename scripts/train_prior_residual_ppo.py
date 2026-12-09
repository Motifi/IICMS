#!/usr/bin/env python
"""Bounded residual-PPO development experiment with a fixed ridge radio prior.

The fixed ridge prior of ``scripts/probe_causal_score_regression.py`` is added
directly to the PPO action logits during both sampling and optimization::

    residual_logits = prior_mbps / 5 + policy_logits - fixed_training_mean

``fixed_training_mean`` is estimated once from the *initial* actor on the fixed
training scenes 420000-420015 and then frozen. The prior itself is frozen and
receives no gradient. Two matched backbones (``track_mlp`` and ``transformer``)
are initialized from each backbone's registered development checkpoint
(``--development-panel``), use the same shared four-frame flat actor, the same
centralized MLP critic, team-rate reward, gamma=0, learning rate, sampling
budget and PPO epochs.

Training scenes are exactly 420000-420015, shuffled and cycled with an RNG
derived from the training seed. Evaluation is exactly 90500-90507, 200 steps
per trajectory, and checks the evaluation digests against the original
registered development baseline.

Every run adds 3200 center-estimation environment steps and 1600 evaluation
environment steps on top of the PPO budget; the metadata records these extra
steps explicitly.

The script is bounded and does not launch other panels, training jobs, or
agents.  Run it with the command in the task description.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEEDS = (0, 5, 15, 30)
TRAIN_SEEDS = (137, 251)
BACKBONES = ("track_mlp", "transformer")
TRAIN_SCENES = tuple(range(420000, 420016))
EVAL_SCENES = tuple(range(90500, 90508))
EPISODE_STEPS = 200
TEMPERATURE = 5.0
DEFAULT_STEPS = 9600
DEFAULT_ROLLOUT_STEPS = 400
EXTRA_CENTER_STEPS = len(TRAIN_SCENES) * EPISODE_STEPS
EXTRA_EVAL_STEPS = len(EVAL_SCENES) * EPISODE_STEPS


class PriorResidualError(RuntimeError):
    """Raised when the registered inputs or training contracts are violated."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PriorResidualError(message)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise PriorResidualError(f"cannot read {path.name}: {error}") from error


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Pure prior/residual/PPO pieces.  These are shared by sampling and updates.
# ---------------------------------------------------------------------------
def augmented_logits(policy_logits: torch.Tensor, prior_mbps: torch.Tensor,
                     fixed_training_mean: torch.Tensor, temperature: float = TEMPERATURE) -> torch.Tensor:
    """Add the frozen ridge prior and subtract the fixed initial-network center."""
    return prior_mbps / float(temperature) + policy_logits - fixed_training_mean


def action_log_prob(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Retain each UE log probability for the shared-policy MAPPO ratio."""
    log_probs = torch.log_softmax(logits, dim=-1)
    picked = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    return picked


def action_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Per-UE categorical entropies."""
    entropy = torch.distributions.Categorical(logits=logits).entropy()
    return entropy


def ratio_from_log_probs(new_log_probs: torch.Tensor, old_log_probs: torch.Tensor) -> torch.Tensor:
    return torch.exp(new_log_probs - old_log_probs)


def sample_residual_actions(policy_logits: torch.Tensor, prior_mbps: torch.Tensor,
                            fixed_training_mean: torch.Tensor,
                            generator: torch.Generator | None = None):
    """Stochastic training sample from exactly the update-time distribution."""
    logits = augmented_logits(policy_logits, prior_mbps, fixed_training_mean)
    distribution = torch.distributions.Categorical(logits=logits)
    actions = distribution.sample() if generator is None else torch.multinomial(
        torch.softmax(logits.reshape(-1, logits.shape[-1]), dim=-1),
        num_samples=1, generator=generator).reshape(logits.shape[:-1])
    return actions, action_log_prob(logits, actions), logits


def clipped_ppo_loss(new_log_probs: torch.Tensor, old_log_probs: torch.Tensor,
                     advantages: torch.Tensor, values: torch.Tensor, returns: torch.Tensor,
                     entropy: torch.Tensor, clip: float = 0.2, value_coef: float = 1.0,
                     entropy_coef: float = 0.01) -> tuple[torch.Tensor, dict]:
    """Standard clipped PPO objective with the actual team reward as value target."""
    ratio = ratio_from_log_probs(new_log_probs, old_log_probs)
    advantages = advantages.reshape(ratio.shape[0], *([1] * (ratio.ndim - 1)))
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages
    policy_loss = -torch.minimum(unclipped, clipped).mean()
    value_loss = 0.5 * (values.reshape(-1) - returns.reshape(-1)).pow(2).mean()
    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy.mean()
    stats = {
        "loss": float(loss.detach()),
        "policy_loss": float(policy_loss.detach()),
        "value_loss": float(value_loss.detach()),
        "entropy": float(entropy.mean().detach()),
        "ratio": float(ratio.mean().detach()),
        "clip_fraction": float(((ratio < 1.0 - clip) | (ratio > 1.0 + clip)).float().mean().detach()),
    }
    return loss, stats


class RidgePrior:
    """Frozen ridge weights: never a trainable parameter, never receives grad."""

    def __init__(self, weights: np.ndarray, bias: np.ndarray):
        self.weights = torch.as_tensor(np.asarray(weights), dtype=torch.float32).detach().clone()
        self.bias = torch.as_tensor(np.asarray(bias), dtype=torch.float32).detach().clone()
        self.weights.requires_grad_(False)
        self.bias.requires_grad_(False)

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return features @ self.weights + self.bias

    def digest(self) -> str:
        payload = self.weights.numpy().tobytes() + self.bias.numpy().tobytes()
        return hashlib.sha256(payload).hexdigest()


def training_sample_sequence(seed: int, speed: int, backbone_index: int) -> list[int]:
    """One shuffled cycle of the fixed 16 training scenes for this run."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(speed)]))
    return [int(value) for value in rng.permutation(TRAIN_SCENES)]


class SceneSampler:
    """Shuffle/cycle 420000-420015 with an RNG derived from the training seed."""

    def __init__(self, seed: int, speed: int, backbone: str):
        self.seed = int(seed)
        self.speed = int(speed)
        self.backbone = backbone
        self.rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, self.speed]))
        self.order: list[int] = []
        self.cycles = 0

    def next_batch(self, count: int) -> list[int]:
        batch: list[int] = []
        while len(batch) < count:
            if not self.order:
                self.order = [int(value) for value in self.rng.permutation(TRAIN_SCENES)]
                self.cycles += 1
            batch.append(self.order.pop(0))
        return batch


def supplement_steps(steps: int) -> dict:
    """Explicit extra env steps, separate from the PPO training budget."""
    runs = len(SPEEDS) * len(TRAIN_SEEDS) * len(BACKBONES)
    return {
        "runs": runs,
        "ppo_steps_per_run": int(steps),
        "center_estimation_steps_per_run": EXTRA_CENTER_STEPS,
        "evaluation_steps_per_run": EXTRA_EVAL_STEPS,
        "extra_steps_per_run": EXTRA_CENTER_STEPS + EXTRA_EVAL_STEPS,
        "total_ppo_steps": runs * int(steps),
        "total_extra_steps": runs * (EXTRA_CENTER_STEPS + EXTRA_EVAL_STEPS),
        "note": "center estimation and evaluation are additional to the PPO budget; "
                "the full experiment does not claim equal total compute with ordinary PPO",
    }


def residual_ppo_step(policy_logits_fn, critic_fn, prior: torch.Tensor,
                      fixed_training_mean: torch.Tensor, batch: dict, actor_optimizer,
                      critic_optimizer, config: dict, actor_parameters=None,
                      critic_parameters=None) -> dict:
    """One gradient step on a cached batch; used by training and the smoke test.

    The prior is the cached causal prior that was used when each action was
    sampled, so the update distribution is identical to the sampling one.
    """
    policy_logits = policy_logits_fn(batch["observations"])
    logits = augmented_logits(policy_logits, prior, fixed_training_mean)
    new_log_probs = action_log_prob(logits, batch["actions"])
    entropy = action_entropy(logits)
    values = critic_fn(batch["share_observations"])
    loss, stats = clipped_ppo_loss(
        new_log_probs, batch["old_log_probs"], batch["advantages"], values, batch["returns"],
        entropy, clip=config["clip"], value_coef=config["value_coef"],
        entropy_coef=config["entropy_coef"])
    actor_optimizer.zero_grad(set_to_none=True)
    critic_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if actor_parameters is None:
        actor_parameters = [parameter for group in actor_optimizer.param_groups
                            for parameter in group["params"]]
    if critic_parameters is None:
        critic_parameters = [parameter for group in critic_optimizer.param_groups
                             for parameter in group["params"]]
    torch.nn.utils.clip_grad_norm_(list(actor_parameters), config["max_grad"])
    torch.nn.utils.clip_grad_norm_(list(critic_parameters), config["max_grad"])
    actor_optimizer.step()
    critic_optimizer.step()
    return stats


# ---------------------------------------------------------------------------
# Real experiment setup
# ---------------------------------------------------------------------------
def development_cell(panel: Path, backbone: str, speed: int, seed: int) -> dict:
    path = panel / f"v{speed}" / f"{backbone}_s{seed}" / "evaluation.json"
    require(path.is_file(), f"missing registered development cell: {path}")
    evaluation = read_json(path)
    config = evaluation.get("config") or {}
    require(int(config.get("num_env_steps", -1)) == 9600,
            f"registered development cell is not 9600 steps: {path}")
    require(config.get("paper_share_actor") == 1 and config.get("paper_peer_baseline") == 0
            and config.get("reward_mode") == "team_rate" and float(config.get("gamma", -1)) == 0.0,
            f"registered cell does not match the shared/team/gamma0 contract: {path}")
    require(config.get("joint_action_head") == "flat" and int(config.get("obs_frames", -1)) == 4,
            f"registered cell is not a four-frame flat actor: {path}")
    require(evaluation.get("evaluation_seeds") == list(EVAL_SCENES),
            f"registered development scenes differ: {path}")
    return evaluation


def load_registered_models(evaluation: dict, env):
    from argparse import Namespace
    from algorithms.algorithm.r_actor_critic import R_Actor, R_Critic

    config = evaluation["config"]
    args = Namespace(**config)
    run_dir = Path(evaluation["run_dir"])
    actor = R_Actor(args, env.observation_space[0], env.action_space[0])
    actor_state = torch.load(run_dir / "models" / "actor_agent0.pt", map_location="cpu", weights_only=True)
    for ue in range(1, int(env.num_agent)):
        other = torch.load(run_dir / "models" / f"actor_agent{ue}.pt",
                           map_location="cpu", weights_only=True)
        if other.keys() != actor_state.keys() or any(
                not torch.equal(actor_state[key], other[key]) for key in actor_state):
            raise PriorResidualError(f"registered actor is not shared across UEs: {run_dir}")
    actor.load_state_dict(actor_state)
    critic = R_Critic(args, env.share_observation_space[0])
    critic.load_state_dict(torch.load(run_dir / "models" / "critic_agent0.pt",
                                     map_location="cpu", weights_only=True))
    actor.train()
    critic.train()
    return actor, critic


def policy_logits(actor, observations: torch.Tensor) -> torch.Tensor:
    """Shared four-frame flat actor logits (before the prior)."""
    return actor.act.action_out.linear(actor.base(observations))


def critic_values(critic, share_observations: torch.Tensor) -> torch.Tensor:
    return critic.v_out(critic.base(share_observations))


def prior_scores(env, observations: np.ndarray, prior: RidgePrior) -> np.ndarray:
    """The exact causal prior computation of probe_radio_prior_policy."""
    from scripts.probe_causal_score_regression import observed
    from scripts.probe_teacher_information import report_features

    local = observed(observations)
    extra = report_features(env.env).reshape(len(observations), -1)
    features = torch.as_tensor(np.concatenate([local, extra], axis=1), dtype=torch.float32)
    return prior(features).numpy()


def build_env(evaluation: dict, seed: int, digest: str | None = None):
    from argparse import Namespace

    from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest

    env = IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**(evaluation["config"] | {"seed": int(seed)})))
    observations = env.reset()
    actual = initial_state_digest(env)
    if digest is not None:
        require(actual == digest, f"initial-state digest mismatch at scene {seed}")
    return env, observations, actual


def estimate_center(actor, evaluation: dict, expected: dict) -> torch.Tensor:
    total = torch.zeros(int(actor.act.action_out.linear.out_features), dtype=torch.float32)
    count = 0
    speed = int(evaluation["config"]["ue_speed"])
    seed = int(evaluation["config"]["seed"])
    for scene in TRAIN_SCENES:
        env, observations, digest = build_env(evaluation, scene)
        key = (speed, seed, scene)
        if key in expected:
            require(expected[key] == digest, f"training digest mismatch at {key}")
        else:
            expected[key] = digest
        for _ in range(EPISODE_STEPS):
            obs = np.asarray(observations, dtype=np.float32)
            with torch.no_grad():
                logits = policy_logits(actor, torch.as_tensor(obs))
            total += logits.sum(dim=0).detach()
            count += int(logits.shape[0])
            actions = logits.argmax(-1).numpy()
            observations = env.step(
                np.eye(int(env.action_space[0].nvec[0]), dtype=np.float32)[actions])[0]
    require(count > 0, "center estimation collected no observations")
    return (total / float(count)).detach()


def collect_batch(actor, critic, env, observations, prior: RidgePrior, fixed_mean: torch.Tensor,
                  scenes: list[int], evaluation: dict, generator: torch.Generator):
    """Roll out the next shuffled/cycled scenes and cache prior + old logprob."""
    batch = {"observations": [], "share_observations": [], "prior_mbps": [], "actions": [],
             "old_log_probs": [], "rewards": [], "values": []}
    for scene in scenes:
        env, observations, _ = build_env(evaluation, scene)
        for _ in range(EPISODE_STEPS):
            obs = np.asarray(observations, dtype=np.float32)
            prior_np = prior_scores(env, obs, prior)
            prior_t = torch.as_tensor(prior_np, dtype=torch.float32)
            with torch.no_grad():
                policy = policy_logits(actor, torch.as_tensor(obs))
                actions, old, _ = sample_residual_actions(policy, prior_t, fixed_mean, generator)
                share = np.concatenate(obs, axis=0)
                value = float(critic_values(critic, torch.as_tensor(share[None, :])).item())
            batch["observations"].append(obs)
            batch["share_observations"].append(share)
            batch["prior_mbps"].append(prior_np)
            batch["actions"].append(actions.numpy())
            batch["old_log_probs"].append(old.numpy())
            batch["values"].append(value)
            observations, rewards, _, _ = env.step(
                np.eye(int(env.action_space[0].nvec[0]), dtype=np.float32)[actions.numpy()])
            batch["rewards"].append(float(np.mean(rewards)))
    result = {
        "observations": np.asarray(batch["observations"], dtype=np.float32),
        "share_observations": np.asarray(batch["share_observations"], dtype=np.float32),
    }
    for key in ("prior_mbps", "actions", "old_log_probs", "rewards", "values"):
        result[key] = torch.as_tensor(np.asarray(batch[key]), dtype=torch.long if key == "actions" else torch.float32)
    return result


def evaluate_actor(actor, env, prior: RidgePrior, fixed_mean: torch.Tensor, evaluation: dict,
                   baseline_digests: list[str]) -> dict[int, float]:
    speed = int(evaluation["config"]["ue_speed"])
    results = {}
    actor.eval()
    for index, scene in enumerate(EVAL_SCENES):
        env, observations, digest = build_env(evaluation, scene, baseline_digests[index])
        total = 0.0
        for _ in range(EPISODE_STEPS):
            obs = np.asarray(observations, dtype=np.float32)
            prior_np = prior_scores(env, obs, prior)
            with torch.no_grad():
                policy = policy_logits(actor, torch.as_tensor(obs))
                actions = augmented_logits(policy, torch.as_tensor(prior_np, dtype=torch.float32),
                                           fixed_mean).argmax(-1).numpy()
            observations, _, _, infos = env.step(
                np.eye(int(env.action_space[0].nvec[0]), dtype=np.float32)[actions])
            total += sum(info["inst_rate"] for info in infos) / 1e6
        results[scene] = total / EPISODE_STEPS
    actor.train()
    return results


def run_training(backbone: str, speed: int, seed: int, evaluation: dict, regression: Path,
                 steps: int, rollout_steps: int, expected_digests: dict) -> tuple[list[dict], list[dict]]:
    env, observations, _ = build_env(evaluation, TRAIN_SCENES[0])
    torch.manual_seed(seed * 1000 + speed * 17)
    actor, critic = load_registered_models(evaluation, env)
    weights = np.load(regression / f"score_v{speed}_extra1.npz", allow_pickle=False)
    prior = RidgePrior(weights["weights"], weights["bias"])
    mean = estimate_center(actor, evaluation, expected_digests)

    config = evaluation["config"]
    ppo_epoch = int(config["ppo_epoch"])
    mini_batches = int(config["num_mini_batch"])
    require(rollout_steps > 0 and rollout_steps % EPISODE_STEPS == 0 and steps % rollout_steps == 0,
            f"steps={steps} must be a positive multiple of rollout={rollout_steps}")
    scene_sampler = SceneSampler(seed, speed, backbone)
    generator = torch.Generator().manual_seed(int(seed) * 1000 + speed * 17)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=float(config["lr"]))
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=float(config["critic_lr"]))
    scenes_per_batch = rollout_steps // EPISODE_STEPS
    require(scenes_per_batch > 0, "rollout must cover at least one 200-step scene")
    curve_rows = []
    updates = steps // rollout_steps
    for update in range(updates):
        scenes = scene_sampler.next_batch(scenes_per_batch)
        batch = collect_batch(actor, critic, env, observations, prior, mean, scenes,
                              evaluation, generator)
        returns = batch["rewards"].clone()
        values = batch["values"].reshape(-1)
        advantages = returns - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        batch["returns"] = returns.reshape(-1, 1)
        batch["advantages"] = advantages
        observations = batch["observations"][-1]
        for _ in range(ppo_epoch):
            permutation = torch.randperm(len(returns))
            for chunk in torch.tensor_split(permutation, mini_batches):
                if len(chunk) == 0:
                    continue
                mini = {key: value[chunk.numpy()] if isinstance(value, np.ndarray) else value[chunk] for key, value in batch.items()
                        if key in ("observations", "share_observations", "prior_mbps", "actions",
                                   "old_log_probs", "returns", "advantages")}
                mini["observations"] = torch.as_tensor(mini["observations"], dtype=torch.float32)
                mini["share_observations"] = torch.as_tensor(mini["share_observations"], dtype=torch.float32)
                stats = residual_ppo_step(
                    lambda obs: policy_logits(actor, obs.reshape(-1, obs.shape[-1])).reshape(
                        obs.shape[0], obs.shape[1], -1),
                    lambda share: critic_values(critic, share),
                    mini["prior_mbps"], mean, mini, actor_optimizer, critic_optimizer,
                    {"clip": float(config["clip_param"]), "value_coef": 1.0,
                     "entropy_coef": float(config["entropy_coef"]),
                     "max_grad": float(config["max_grad_norm"])},
                    actor.parameters(), critic.parameters())
        curve_rows.append(dict(
            backbone=backbone, speed=speed, train_seed=seed, update=update + 1,
            env_steps=(update + 1) * rollout_steps,
            mean_team_reward=float(batch["rewards"].mean()),
            state_value=float(batch["values"].mean()),
            **stats))

    baseline = evaluation["scenarios"]
    baseline_digests = [scene["initial_state_digest"] for scene in baseline]
    rates = evaluate_actor(actor, env, prior, mean, evaluation, baseline_digests)
    scenes_rows = []
    for index, scene in enumerate(baseline):
        rate = rates[int(scene["scenario_seed"])]
        scenes_rows.append(dict(
            backbone=backbone, speed=speed, train_seed=seed,
            scenario=scene["scenario_seed"],
            baseline_mbps=f"{float(scene['sum_rate_mbps']):.6f}",
            residual_mbps=f"{rate:.6f}",
            delta_mbps=f"{rate - float(scene['sum_rate_mbps']):.6f}",
            baseline_digest=scene["initial_state_digest"],
            digest_ok="true",
        ))
    return curve_rows, scenes_rows


def prior_digest(regression: Path, speed: int) -> str:
    weights = np.load(regression / f"score_v{speed}_extra1.npz", allow_pickle=False)
    return RidgePrior(weights["weights"], weights["bias"]).digest()


def required_same_settings(evaluations: dict) -> None:
    """Both backbones must share reward, discount, actor sharing, budget, critic and PPO settings."""
    keys = ("num_env_steps", "lr", "critic_lr", "ppo_epoch", "num_mini_batch", "clip_param",
            "entropy_coef", "max_grad_norm", "hidden_size", "critic_hidden_size",
            "reward_mode", "gamma", "paper_share_actor", "obs_frames", "joint_action_head")
    for speed in SPEEDS:
        for seed in TRAIN_SEEDS:
            left = evaluations["track_mlp", speed, seed]["config"]
            right = evaluations["transformer", speed, seed]["config"]
            for key in keys:
                require(left.get(key) == right.get(key),
                        f"backbones differ on {key} for speed={speed} seed={seed}")
            require(str(left.get("critic_backbone", "")).lower() == "mlp",
                    "the centralized critic must be the MLP critic")
            require(left.get("reward_mode") == "team_rate" and float(left.get("gamma", -1)) == 0.0,
                    "the experiment requires team reward and gamma=0")
            require(int(left.get("paper_share_actor", -1)) == 1
                    and left.get("joint_action_head") == "flat"
                    and int(left.get("obs_frames", -1)) == 4,
                    "the experiment requires the shared four-frame flat actor")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-panel", required=True, type=Path,
                        help="registered shared four-frame development checkpoint panel")
    parser.add_argument("--regression", required=True, type=Path,
                        help="directory with causal_score_regression score_v*_extra1.npz")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--rollout-steps", type=int, default=DEFAULT_ROLLOUT_STEPS)
    args = parser.parse_args(argv)
    try:
        torch.set_num_threads(1)
        panel = args.development_panel.resolve()
        regression = args.regression.resolve()
        output = args.out.resolve()
        require(panel.is_dir(), f"development panel does not exist: {panel}")
        require(regression.is_dir(), f"regression directory does not exist: {regression}")
        require(args.steps > 0 and args.steps % args.rollout_steps == 0,
                "--steps must be a positive multiple of --rollout-steps")
        evaluations = {}
        for backbone in BACKBONES:
            for speed in SPEEDS:
                for seed in TRAIN_SEEDS:
                    evaluations[backbone, speed, seed] = development_cell(panel, backbone, speed, seed)
        require(all((regression / f"score_v{speed}_extra1.npz").is_file() for speed in SPEEDS),
                "regression directory lacks score_v*_extra1.npz weights")
        required_same_settings(evaluations)
        output.mkdir(parents=True, exist_ok=True)

        digest_expected: dict = {}
        curve_rows, scenes_rows, metadata_runs = [], [], []
        for backbone in BACKBONES:
            for speed in SPEEDS:
                for seed in TRAIN_SEEDS:
                    evaluation = evaluations[backbone, speed, seed]
                    supplement = supplement_steps(args.steps)
                    curve, scenes = run_training(
                        backbone, speed, seed, evaluation, regression,
                        args.steps, args.rollout_steps, digest_expected)
                    curve_rows.extend(curve)
                    scenes_rows.extend(scenes)
                    metadata_runs.append({
                        "backbone": backbone, "speed": speed, "training_seed": seed,
                        "run_dir": str(Path(evaluation["run_dir"]).relative_to(ROOT)).replace("\\", "/"),
                        "ppo_epochs": int(evaluation["config"]["ppo_epoch"]),
                        "num_mini_batch": int(evaluation["config"]["num_mini_batch"]),
                        "lr": float(evaluation["config"]["lr"]),
                        "critic_lr": float(evaluation["config"]["critic_lr"]),
                        "rollout_steps": int(args.rollout_steps),
                        "ppo_steps": int(args.steps),
                        "extra_steps": supplement,
                        "prior_sha256": prior_digest(regression, speed),
                        "train_scene_order": training_sample_sequence(seed, speed,
                                                                     BACKBONES.index(backbone)),
                    })
        write_csv(output / "curves.csv", curve_rows)
        write_csv(output / "scenes.csv", scenes_rows)
        write_json(output / "metadata.json", {
            "development_panel": str(panel.relative_to(ROOT)).replace("\\", "/"),
            "regression": str(regression.relative_to(ROOT)).replace("\\", "/"),
            "train_scenes": list(TRAIN_SCENES),
            "eval_scenes": list(EVAL_SCENES),
            "episode_steps": EPISODE_STEPS,
            "speeds": list(SPEEDS),
            "training_seeds": list(TRAIN_SEEDS),
            "backbones": list(BACKBONES),
            "residual_rule": "prior_mbps / 5 + policy_logits - fixed_training_mean",
            "temperature": TEMPERATURE,
            "sampling": "stochastic categorical during training; argmax during evaluation",
            "value_target": "actual team-rate reward with gamma=0",
            "prior_fixed": True,
            "extra_steps": supplement_steps(args.steps),
            "runs": metadata_runs,
            "command": " ".join([str(ROOT / "scripts" / "train_prior_residual_ppo.py")] + sys.argv[1:]),
        })
        print(f"wrote {len(scenes_rows)} scene rows and {len(curve_rows)} curve rows to {output}")
        return 0
    except PriorResidualError as error:
        print(f"[prior-residual] ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
