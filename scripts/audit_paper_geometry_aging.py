#!/usr/bin/env python
"""Development diagnostic: 2x2 geometry x aging interventions on fixed policies.

Methods
-------
* ``shared_tf``: the frozen four-frame shared Transformer from
  ``scripts.train_paper_interference_feedback.PANEL``.
* ``paper_original``: the paper's 30 independent actors from
  ``scripts.audit_actor_attribution.STAGES['independent_original']``.

The official deterministic inference pieces are reused: ``RMAPPOPolicy``,
``SharedPolicyActor`` / ``SeparatePolicyActor`` and ``encode_action`` from
``utils.policy_evaluation`` (the same path as ``evaluate_iicms``).

Interventions (applied after env.reset and after the registered digest check)
------------------------------------------------------------------------------
geometry=1: normal mobility.
geometry=0: set ``core._advance_positions`` to a no-op after reset; positions
            must remain fixed.
aging=1: original PaperDownlink aging/CSI report.
aging=0: set ``radio.rho = ones_like`` and ``radio.age_s = zeros_like`` after
         reset, while leaving the actual small-scale codebook and RNG stream
         untouched.  This is deliberately different from the existing
         ideal-CSI test that changes only the estimate to actual: here the
         reported/transmitted aging coefficients are idealised, not the actual
         channel.

Only development scenes 90500-90507, training seeds 137/251 and speeds
0/5/15/30 are used, with 200 continuous decision steps per trajectory.  The
script writes cells.csv, results.json and a concise Chinese report.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from argparse import Namespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest  # noqa: E402
from utils.policy_evaluation import (  # noqa: E402
    PhysicalEvaluation, SeparatePolicyActor, SharedPolicyActor, encode_action,
)
from algorithms.algorithm.rMAPPOPolicy import RMAPPOPolicy  # noqa: E402
from scripts.train_paper_interference_feedback import PANEL  # noqa: E402
from scripts.audit_actor_attribution import STAGES  # noqa: E402

SPEEDS = (0, 5, 15, 30)
TRAIN_SEEDS = (137, 251)
SCENARIOS = tuple(range(90500, 90508))
METHODS = ("shared_tf", "paper_original")
COMBOS = ((1, 1), (0, 1), (1, 0), (0, 0))
OUT_DEFAULT = ROOT / "analysis_outputs" / "paper_mobile" / "geometry_aging_v1"
PAPER_PANEL = STAGES["independent_original"]["panel"]
FIELDS = (
    "method", "model", "actor", "backbone", "speed", "train_seed", "scenario",
    "geometry", "aging", "rate_mbps", "digest", "digest_ok",
    "post_intervention_digest", "position_shift_m", "position_frozen",
    "rho_mean", "age_mean", "checkpoint",
)


class GeometryAgingError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise GeometryAgingError(message)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/") if path.is_relative_to(ROOT) else str(path)


# ---------------------------------------------------------------------------
# 2x2 definitions and closure
# ---------------------------------------------------------------------------
def decompose(y11: float, y01: float, y10: float, y00: float) -> dict:
    """Main effects and interaction for G/A coded +1/-1; closure below."""
    y11, y01, y10, y00 = (float(v) for v in (y11, y01, y10, y00))
    mean = (y11 + y01 + y10 + y00) / 4.0
    geometry = (y11 + y10 - y01 - y00) / 2.0
    aging = (y11 + y01 - y10 - y00) / 2.0
    interaction = y11 - y10 - y01 + y00
    return {"mean": mean, "geometry": geometry, "aging": aging, "interaction": interaction}


def reconstruct(decomposition: dict) -> dict:
    mean = decomposition["mean"]
    geometry = decomposition["geometry"]
    aging = decomposition["aging"]
    interaction = decomposition["interaction"]
    return {
        (1, 1): mean + geometry / 2 + aging / 2 + interaction / 4,
        (0, 1): mean - geometry / 2 + aging / 2 - interaction / 4,
        (1, 0): mean + geometry / 2 - aging / 2 - interaction / 4,
        (0, 0): mean - geometry / 2 - aging / 2 + interaction / 4,
    }


def closure_error(y11: float, y01: float, y10: float, y00: float) -> float:
    decomposition = decompose(y11, y01, y10, y00)
    rebuilt = reconstruct(decomposition)
    actual = {(1, 1): y11, (0, 1): y01, (1, 0): y10, (0, 0): y00}
    return max(abs(rebuilt[key] - actual[key]) for key in actual)


# ---------------------------------------------------------------------------
# Interventions
# ---------------------------------------------------------------------------
def apply_interventions(core, radio, geometry: int, aging: int) -> None:
    """Apply the diagnostic interventions after reset/digest checks."""
    require(geometry in (0, 1) and aging in (0, 1), "geometry/aging must be 0 or 1")
    if geometry == 0:
        core._advance_positions = lambda: None
    if aging == 0:
        radio.rho = np.ones_like(radio.rho)
        radio.age_s = np.zeros_like(radio.age_s)


def position_shift(start: np.ndarray, end: np.ndarray) -> tuple[float, float]:
    delta = np.linalg.norm(np.asarray(end, dtype=float) - np.asarray(start, dtype=float), axis=1)
    return float(np.mean(delta)), float(np.max(delta))


# ---------------------------------------------------------------------------
# Official policy loading and deterministic episodes
# ---------------------------------------------------------------------------
def evaluation_for(panel: Path, actor: str, speed: int, seed: int) -> dict:
    path = panel / f"v{speed}" / f"{actor}_s{seed}" / "evaluation.json"
    require(path.is_file(), f"missing reference evaluation: {path}")
    evaluation = read_json(path)
    require(evaluation.get("evaluation_seeds") == list(SCENARIOS),
            f"reference scenes differ: {path}")
    require(float(evaluation.get("objective_seconds", -1)) == 100.0
            and int(evaluation.get("horizon", -1)) == 200,
            f"reference is not 100 s / 200 steps: {path}")
    return evaluation


def build_args(env, config: dict) -> Namespace:
    args = Namespace(**config)
    args.actor_token_dim = env.obs_token_dim
    args.critic_token_dim = env.signal_obs_dim
    args.joint_num_modes = env.joint_num_modes
    args.joint_num_sizes = env.joint_num_sizes
    args.joint_num_actions = env.joint_num_actions
    args.joint_valid_action_indices = list(env.joint_action_indices)
    args.joint_num_cluster_choices = int(env.env.joint_num_cluster_choices)
    args.joint_cluster_choice_ranks = [list(ranks) for ranks in env.env.cluster_choice_ranks]
    args.joint_cluster_choice_sizes = list(env.env.cluster_choice_sizes)
    args.joint_action_cluster_choice = list(env.env.joint_action_cluster_choice)
    args.joint_num_ap_tokens = int(env.joint_num_ap_tokens)
    args.device = "cpu"
    return args


def make_policy(env, args: Namespace, run_dir: Path, agent: int):
    policy = RMAPPOPolicy(
        args, env.observation_space[agent], env.share_observation_space[agent],
        env.action_space[agent], device=torch.device("cpu"))
    actor_path = run_dir / "models" / f"actor_agent{agent}.pt"
    require(actor_path.is_file(), f"missing actor checkpoint: {actor_path}")
    policy.actor.load_state_dict(torch.load(actor_path, map_location="cpu", weights_only=True))
    policy.actor.eval()
    policy.critic.eval()
    return policy


def load_actors(method: str, evaluation: dict, env):
    run_dir = Path(evaluation["run_dir"])
    args = build_args(env, evaluation["config"])
    if method == "shared_tf":
        policy = make_policy(env, args, run_dir, 0)
        return SharedPolicyActor(policy, torch.device("cpu"), env.num_agent), (args, policy)
    policies = [make_policy(env, args, run_dir, agent) for agent in range(env.num_agent)]
    return SeparatePolicyActor(policies, torch.device("cpu"), env.num_agent), (args, policies)


def run_episode(method: str, actor, evaluation: dict, scene: int,
                geometry: int, aging: int) -> dict:
    episode = Namespace(**(evaluation["config"] | {"seed": scene}))
    env = IICMSMobileDiscreteActionEnv()
    env.configure(episode)
    torch.manual_seed(int(scene))
    observations = env.reset()
    digest = initial_state_digest(env)
    expected = next(s["initial_state_digest"] for s in evaluation["scenarios"]
                    if int(s["scenario_seed"]) == scene)
    require(digest == expected, f"initial-state digest mismatch for scene {scene}")
    core = env.env
    radio = core._radio
    start = np.asarray(core.users_xy, dtype=float).copy()
    apply_interventions(core, radio, geometry, aging)
    post_digest = initial_state_digest(env)
    require(post_digest == expected, "intervention changed the registered initial-state digest")
    rho_mean = float(np.mean(radio.rho))
    age_mean = float(np.mean(radio.age_s))
    actor.reset()
    rates = []
    for _ in range(200):
        action = actor.act(observations)
        env_actions = [encode_action(env, row) for row in action]
        observations, _, _, infos = env.step(env_actions)
        rates.append(sum(float(info["inst_rate"]) for info in infos) / 1e6)
    end = np.asarray(core.users_xy, dtype=float)
    mean_shift, max_shift = position_shift(start, end)
    frozen = bool(np.array_equal(start, end))
    if geometry == 0:
        require(frozen, f"geometry=0 moved users at speed {evaluation['config']['ue_speed']}")
    if geometry == 1 and float(evaluation["config"]["ue_speed"]) > 0:
        require(max_shift > 0.0, "geometry=1 did not move users")
    if float(evaluation["config"]["ue_speed"]) == 0:
        require(frozen, "speed 0 should not move users")
    return {
        "method": method, "rate_mbps": float(np.mean(rates)), "digest": digest,
        "digest_ok": True, "post_intervention_digest": post_digest,
        "position_shift_m": max_shift, "position_frozen": frozen,
        "rho_mean": rho_mean, "age_mean": age_mean,
    }


# ---------------------------------------------------------------------------
# Bootstrap over paired seeds/scenes (not steps)
# ---------------------------------------------------------------------------
def bootstrap_mean_ci(values: np.ndarray, draws: int = 10000, seed: int = 811) -> tuple[float, list]:
    array = np.asarray(values, dtype=float)
    require(array.ndim == 2 and array.size > 0, "bootstrap expects a seed x scene matrix")
    rng = np.random.default_rng(seed)
    ns, nc = array.shape
    i = rng.integers(ns, size=(draws, ns, 1))
    j = rng.integers(nc, size=(draws, 1, nc))
    sampled = array[i, j].mean(axis=(1, 2))
    low, high = np.percentile(sampled, [2.5, 97.5])
    return float(array.mean()), [float(low), float(high)]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--speeds", default=",".join(str(v) for v in SPEEDS))
    parser.add_argument("--train-seeds", default=",".join(str(v) for v in TRAIN_SEEDS))
    parser.add_argument("--scenarios", default=",".join(str(v) for v in SCENARIOS))
    args = parser.parse_args(argv)
    try:
        torch.set_num_threads(1)
        output = args.out.resolve()
        methods = tuple(part.strip() for part in args.methods.split(",") if part.strip())
        speeds = tuple(int(part) for part in args.speeds.split(",") if part.strip())
        seeds = tuple(int(part) for part in args.train_seeds.split(",") if part.strip())
        scenes = tuple(int(part) for part in args.scenarios.split(",") if part.strip())
        require(methods and all(method in METHODS for method in methods),
                f"unsupported methods: {methods}")
        require(all(value in SPEEDS for value in speeds), "unsupported speed")
        require(all(value in TRAIN_SEEDS for value in seeds), "unsupported training seed")
        require(all(value in SCENARIOS for value in scenes), "unsupported scenario")
        cells, manifests = {}, []
        closure_errors = []
        reproduction_errors = []
        speed0_diffs = []
        for method in methods:
            panel = PANEL if method == "shared_tf" else PAPER_PANEL
            actor_name = "transformer" if method == "shared_tf" else "original"
            for speed in speeds:
                for seed in seeds:
                    evaluation = evaluation_for(panel, actor_name, speed, seed)
                    env = IICMSMobileDiscreteActionEnv()
                    env.configure(Namespace(**evaluation["config"]))
                    actor, loaded = load_actors(method, evaluation, env)
                    manifests.append({
                        "method": method, "speed": speed, "train_seed": seed,
                        "model_identity": "shared four-frame Transformer" if method == "shared_tf"
                        else "paper 30 independent actors",
                        "actor": actor_name, "backbone": evaluation["config"].get("paper_actor", ""),
                        "run_dir": relative(Path(evaluation["run_dir"])),
                        "checkpoint_files": [f"actor_agent{i}.pt" for i in
                                             range(1 if method == "shared_tf" else env.num_agent)],
                    })
                    for scene in scenes:
                        expected = float(next(s["sum_rate_mbps"] for s in evaluation["scenarios"]
                                              if int(s["scenario_seed"]) == scene))
                        combo_rates = {}
                        for geometry, aging in COMBOS:
                            result = run_episode(method, actor, evaluation, scene,
                                                 geometry, aging)
                            row = {
                                "method": method,
                                "model": manifests[-1]["model_identity"],
                                "actor": actor_name,
                                "backbone": manifests[-1]["backbone"],
                                "speed": speed, "train_seed": seed, "scenario": scene,
                                "geometry": geometry, "aging": aging,
                                "rate_mbps": result["rate_mbps"], "digest": result["digest"],
                                "digest_ok": result["digest_ok"],
                                "post_intervention_digest": result["post_intervention_digest"],
                                "position_shift_m": result["position_shift_m"],
                                "position_frozen": result["position_frozen"],
                                "rho_mean": result["rho_mean"], "age_mean": result["age_mean"],
                                "checkpoint": manifests[-1]["run_dir"],
                            }
                            require((method, speed, seed, scene, geometry, aging) not in cells,
                                    "duplicate cell")
                            cells[method, speed, seed, scene, geometry, aging] = row
                            combo_rates[geometry, aging] = result["rate_mbps"]
                        reference = combo_rates[1, 1]
                        reproduction_errors.append(abs(reference - expected))
                        speed0 = max(abs(value - reference) for value in combo_rates.values())
                        if speed == 0:
                            speed0_diffs.append(speed0)
                        y11, y01, y10, y00 = (combo_rates[1, 1], combo_rates[0, 1],
                                              combo_rates[1, 0], combo_rates[0, 0])
                        closure_errors.append(closure_error(y11, y01, y10, y00))
                    print(f"{method} v{speed} s{seed} done", flush=True)
        require(max(reproduction_errors) <= 1e-7,
                f"reference reproduction failed: max error {max(reproduction_errors)}")
        if 0 in speeds:
            require(max(speed0_diffs) <= 1e-9,
                    f"speed-0 four-combo equivalence failed: max {max(speed0_diffs)}")
        require(max(closure_errors) <= 1e-12, "2x2 closure check failed")
        output.mkdir(parents=True, exist_ok=True)
        rows = list(cells.values())
        with (output / "cells.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        effects, tf_minus_paper = summarize(cells, methods, speeds, seeds, scenes)
        results = {
            "meta": {
                "scope": "development-only geometry x aging 2x2 diagnostic; no protocol change",
                "methods": list(methods), "speeds": list(speeds),
                "train_seeds": list(seeds), "scenarios": list(scenes),
                "episode_steps": 200, "episode_seconds": 100,
                "combos": [{"geometry": g, "aging": a} for g, a in COMBOS],
                "geometry_0": "after reset/digest, core._advance_positions is a no-op",
                "aging_0": "after reset/digest, radio.rho=1 and radio.age_s=0; actual codebook/RNG untouched",
                "bootstrap": "paired resampling of training seeds and scenes; steps are averaged before resampling",
                "reproduction": {"max_abs_error_mbps": max(reproduction_errors),
                                 "tolerance_mbps": 1e-7, "passed": True},
                "speed0_equivalence": {"max_abs_error_mbps": max(speed0_diffs or [0.0]),
                                       "passed": True},
                "closure": {"max_abs_error_mbps": max(closure_errors), "passed": True},
                "manifests": manifests,
            },
            "effects": effects,
            "tf_minus_paper": tf_minus_paper,
        }
        write_json(output / "results.json", results)
        (output / "report.md").write_text(render_report(results, cells), encoding="utf8")
        print(f"wrote {len(rows)} cells to {output}")
        return 0
    except GeometryAgingError as error:
        print(f"[geometry-aging] ERROR: {error}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def summarize(cells: dict, methods, speeds, seeds, scenes):
    effects, tf_minus_paper = {}, {}
    for method in methods:
        effects[method] = {}
        for speed in speeds:
            geometry_values, aging_values, interaction_values = [], [], []
            for seed in seeds:
                for scene in scenes:
                    y11 = cells[method, speed, seed, scene, 1, 1]["rate_mbps"]
                    y01 = cells[method, speed, seed, scene, 0, 1]["rate_mbps"]
                    y10 = cells[method, speed, seed, scene, 1, 0]["rate_mbps"]
                    y00 = cells[method, speed, seed, scene, 0, 0]["rate_mbps"]
                    decomposition = decompose(y11, y01, y10, y00)
                    geometry_values.append(decomposition["geometry"])
                    aging_values.append(decomposition["aging"])
                    interaction_values.append(decomposition["interaction"])
            geometry = np.asarray(geometry_values).reshape(len(seeds), len(scenes))
            aging = np.asarray(aging_values).reshape(len(seeds), len(scenes))
            interaction = np.asarray(interaction_values).reshape(len(seeds), len(scenes))
            geometry_mean, geometry_ci = bootstrap_mean_ci(geometry)
            aging_mean, aging_ci = bootstrap_mean_ci(aging)
            interaction_mean, interaction_ci = bootstrap_mean_ci(interaction)
            effects[method][str(speed)] = {
                "geometry_main_effect_mbps": geometry_mean,
                "geometry_main_effect_ci95": geometry_ci,
                "aging_main_effect_mbps": aging_mean,
                "aging_main_effect_ci95": aging_ci,
                "interaction_mbps": interaction_mean,
                "interaction_ci95": interaction_ci,
                "definition": {
                    "geometry_main": "(Y11+Y10-Y01-Y00)/2",
                    "aging_main": "(Y11+Y01-Y10-Y00)/2",
                    "interaction": "Y11-Y10-Y01+Y00",
                    "cell_order": "geometry=1/aging=1, geometry=0/aging=1, geometry=1/aging=0, geometry=0/aging=0",
                },
            }
    if "shared_tf" in methods and "paper_original" in methods:
        for speed in speeds:
            tf_minus_paper[str(speed)] = {}
            for geometry, aging in COMBOS:
                values = np.asarray([
                    cells["shared_tf", speed, seed, scene, geometry, aging]["rate_mbps"]
                    - cells["paper_original", speed, seed, scene, geometry, aging]["rate_mbps"]
                    for seed in seeds for scene in scenes], dtype=float).reshape(len(seeds), len(scenes))
                mean, ci = bootstrap_mean_ci(values)
                tf_minus_paper[str(speed)][f"g{geometry}a{aging}"] = {
                    "mean_mbps": mean, "ci95": ci,
                }
    return effects, tf_minus_paper


def render_report(results: dict, cells: dict) -> str:
    lines = [
        "# 几何 × 信道老化 2×2 开发诊断", "",
        "仅使用开发场景 90500–90507、训练种子 137/251、速度 0/5/15/30，每条轨迹连续 200 步（100 秒）。"
        "所有组合均在 reset 与登记 digest 校验之后施加干预，未改变主实验协议。", "",
        "## 参考复现与干预核验", "",
        f"- geometry=1, aging=1 对参考吞吐最大绝对误差：{results['meta']['reproduction']['max_abs_error_mbps']:.3e} Mbps（阈值 1e-7）。",
        f"- 速度 0 四组合最大差：{results['meta']['speed0_equivalence']['max_abs_error_mbps']:.3e} Mbps。",
        f"- 2×2 闭合核验最大误差：{results['meta']['closure']['max_abs_error_mbps']:.3e} Mbps。",
        "- geometry=0 的用户位置保持不动；geometry=1 在动态速度下产生位移；所有格子的初始 digest 与登记轨迹一致。", "",
        "## 每速度 TF 相对论文 30 独立 Actor 的配对优势（Mbps [95% CI]）", "",
        "| 速度 | g=1,a=1 | g=0,a=1 | g=1,a=0 | g=0,a=0 |", "|---:|---:|---:|---:|---:|",
    ]
    for speed in results["meta"]["speeds"]:
        table = results["tf_minus_paper"].get(str(speed), {})
        values = []
        for geometry, aging in COMBOS:
            item = table.get(f"g{geometry}a{aging}")
            values.append("不可用" if item is None else
                          f"{item['mean_mbps']:+.2f} [{item['ci95'][0]:+.2f}, {item['ci95'][1]:+.2f}]")
        lines.append(f"| {speed} | " + " | ".join(values) + " |")
    lines.extend(["", "## 几何/老化主效应与交互（Mbps [95% CI]）", "",
                  "定义：`G=(Y11+Y10-Y01-Y00)/2`，`A=(Y11+Y01-Y10-Y00)/2`，`I=Y11-Y10-Y01+Y00`；"
                  "Y11/Y01/Y10/Y00 按 geometry/aging 展开。闭合核验由 M,G,A,I 重建四格。", "",
                  "| 方法 | 速度 | 几何主效应 | 老化主效应 | 交互 |", "|---|---:|---:|---:|---:|"])
    for method in results["meta"]["methods"]:
        for speed in results["meta"]["speeds"]:
            item = results["effects"][method][str(speed)]
            lines.append(
                f"| {method} | {speed} | "
                f"{item['geometry_main_effect_mbps']:+.2f} [{item['geometry_main_effect_ci95'][0]:+.2f}, "
                f"{item['geometry_main_effect_ci95'][1]:+.2f}] | "
                f"{item['aging_main_effect_mbps']:+.2f} [{item['aging_main_effect_ci95'][0]:+.2f}, "
                f"{item['aging_main_effect_ci95'][1]:+.2f}] | "
                f"{item['interaction_mbps']:+.2f} [{item['interaction_ci95'][0]:+.2f}, "
                f"{item['interaction_ci95'][1]:+.2f}] |")
    lines.extend([
        "", "## 说明", "",
        "- 老化干预在 reset 后把 `radio.rho` 置 1、`radio.age_s` 置 0，保留实际小尺度码本与随机数推进；"
        "它不是已有“仅把 estimate 改为 actual”的 ideal-CSI 测试。",
        "- 区间按训练种子/场景配对重抽样（10000 次），每个 200 步轨迹先聚合为场景均值，步不被当作独立重复。",
        "- 这是开发集物理归因诊断，不修改、不替代主实验协议，也不用于盲测结论。", "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
