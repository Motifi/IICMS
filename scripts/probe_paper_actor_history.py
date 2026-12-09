"""Intervene on report history for a shared paper actor on development trajectories."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()

import numpy as np
import torch
from algorithms.algorithm.r_actor_critic import R_Actor
from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest
from run_mobile_study import read, write
from utils.paper_observation import FRAME


def repeat_latest(obs):
    frames = obs.reshape(len(obs), -1, FRAME)
    return np.repeat(frames[:, -1:], frames.shape[1], axis=1).reshape(obs.shape)


def shared_network(env, evaluation):
    config = evaluation["config"]
    if not (config["paper_share_actor"] and config["joint_action_head"] == "flat"
            and config["obs_frames"] == 4 and not config["actor_current_frame"]):
        raise ValueError("A shared four-frame flat policy is required")
    model = Path(evaluation["run_dir"]) / "models"
    actor = R_Actor(argparse.Namespace(**config), env.observation_space[0], env.action_space[0])
    state = torch.load(model / "actor_agent0.pt", weights_only=True, map_location="cpu")
    for ue in range(1, env.num_agent):
        other = torch.load(model / f"actor_agent{ue}.pt", weights_only=True, map_location="cpu")
        if other.keys() != state.keys() or any(not torch.equal(state[k], other[k]) for k in state):
            raise ValueError("Weights differ across UEs")
    actor.load_state_dict(state)
    return torch.nn.Sequential(actor.base, actor.act.action_out.linear).eval()


@torch.inference_mode()
def trajectory(network, evaluation, scene, intervene=False, *, confidence=None):
    env = IICMSMobileDiscreteActionEnv()
    env.configure(argparse.Namespace(**(evaluation["config"] | {"seed": scene["scenario_seed"]})))
    obs = env.reset()
    assert initial_state_digest(env) == scene["initial_state_digest"]
    names = env.env.action_names
    encoding = np.eye(len(names), dtype=np.float32)
    rates, distances, changes = [], [], 0
    counts = Counter()
    errors = Counter()
    has_forecast = hasattr(network[0], "motion_forecast") and not intervene
    for _ in range(scene["decision_steps"]):
        original = np.asarray(obs, dtype=np.float32)
        replacement = repeat_latest(original)
        if intervene:
            indices = network(torch.from_numpy(replacement)).argmax(-1).numpy()
        else:
            inputs = torch.from_numpy(np.concatenate([original, replacement]))
            full, repeated = network(inputs).softmax(-1).chunk(2)
            indices = full.argmax(-1).numpy()
            if confidence is not None:
                best=full.topk(2,dim=-1).values
                confidence["max_probability_sum"]+=float(best[:,0].sum())
                confidence["probability_margin_sum"]+=float((best[:,0]-best[:,1]).sum())
                confidence["entropy_sum"]-=float(torch.xlogy(full,full).sum())
                confidence["decisions"]+=len(full)
            changes += np.count_nonzero(indices != repeated.argmax(-1).numpy())
            distances.append(0.5 * (full - repeated).abs().sum(-1).mean().item())
        counts.update(names[i] for i in indices)
        obs, _, dones, infos = env.step(encoding[indices])
        if has_forecast:
            from algorithms.algorithm.paper_batched_ppo import motion_targets
            current = torch.from_numpy(original)
            following = torch.as_tensor(obs)
            continuing = ~torch.as_tensor(dones).reshape(len(current), 1)
            target, valid = motion_targets(current, following, continuing)
            predicted = network[0].motion_forecast(network[0](current))
            # Target units are 10 metres; accumulate squared error in square metres.
            errors["forecast_observations"] += int(valid.sum())
            errors["forecast_squared_error_m2"] += 100 * (predicted-target)[valid].square().sum().item()
            errors["persistence_squared_error_m2"] += 100 * target[valid].square().sum().item()
        rates.append(sum(item["inst_rate"] for item in infos) / 1e6)
    mean = float(np.mean(rates))
    if not intervene:
        np.testing.assert_allclose(mean, scene["sum_rate_mbps"], rtol=1e-9, atol=1e-8)
        assert dict(counts) == {k:int(v) for k,v in scene["joint_action_counts"].items() if v}
    return mean, int(changes), float(np.mean(distances)) if distances else None, dict(errors)


def probe(evaluation_path):
    e = read(evaluation_path)
    if e["evaluation_phase"] != "validation" or e["evaluation_seeds"] != list(range(90500, 90508)):
        raise ValueError("This intervention requires the registered development panel")
    env = IICMSMobileDiscreteActionEnv()
    env.configure(argparse.Namespace(**e["config"]))
    network = shared_network(env, e)
    rows = []
    for s in e["scenarios"]:
        assert s["decision_steps"] == 200
        full, changes, distance, errors = trajectory(network, e, s)
        # Deterministic actions and equal initial states imply identical closed-loop
        # trajectories until the first differing action.
        repeated = trajectory(network, e, s, True)[0] if changes else full
        rows.append(dict(speed=e["config"]["ue_speed"], actor=e["config"]["paper_actor"],
                         train_seed=e["config"]["seed"], scenario=s["scenario_seed"],
                         decisions=env.num_agent*200, changed_decisions=changes,
                         mean_total_variation=distance, full_mbps=full, repeated_mbps=repeated,
                         history_gain_mbps=full-repeated, **errors))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("development_panel", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = []
    for speed in (0, 5, 15, 30):
        for seed in (137, 251):
            for actor in ("transformer", "track_mlp"):
                path = args.development_panel / f"v{speed}/{actor}_s{seed}/evaluation.json"
                rows.extend(probe(path))
                print(speed, seed, actor, flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "scenes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for speed in (0, 5, 15, 30):
        for actor in ("transformer", "track_mlp"):
            group = [r for r in rows if r["speed"] == speed and r["actor"] == actor]
            summary.append(dict(speed=speed, actor=actor, scenes=len(group),
                decisions=sum(r["decisions"] for r in group),
                changed_decisions=sum(r["changed_decisions"] for r in group),
                mean_total_variation=np.mean([r["mean_total_variation"] for r in group]),
                history_gain_mbps=np.mean([r["history_gain_mbps"] for r in group])))
            n = sum(r.get("forecast_observations", 0) for r in group)
            if n:
                for model in ("forecast", "persistence"):
                    total = sum(r[model + "_squared_error_m2"] for r in group)
                    summary[-1][model + "_rmse_m"] = np.sqrt(total / n)
    write(args.output/"summary.json", summary)


if __name__ == "__main__":
    main()
