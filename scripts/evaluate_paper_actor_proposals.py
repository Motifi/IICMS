#!/usr/bin/env python
"""Small-budget action-selection experiment with trained actor proposers.

Three proposers propose joint actions every 200-step decision:
  * prior alone (frozen ridge causal scores);
  * prior + 5 * (Transformer logits - teacher-trained center);
  * prior + 5 * (matched-MLP logits - teacher-trained center).

At each decision we build exactly eight candidate joint profiles: the calibrated
anchor, the proposer argmax, and six independent samples from
softmax(proposer_score / 5).  All candidates are scored with the same eight pairs
of synthetic channels drawn only from the arrived gain and rho reports.  The
best candidate is then applied to the real environment; the realized channel is
never used for selection.  Candidate ties prefer the anchor.

Only development panel
``analysis_outputs/paper_mobile/history_ablation_build/src/analysis_outputs/
paper_mobile/credit_551532706a_f4/credit_551532706a_f4_p0`` is read for trained
actor checkpoints.  Centers use only the causal_teacher_training_v1 training
observations (410000-410015).  Evaluation uses 90500-90507 only.  Results are
appended per cell with a resumable, version-guarded state file.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_OUT = ROOT / "analysis_outputs" / "paper_mobile" / "actor_proposals_v1"
EXPERIMENT_VERSION = 1
SPEEDS = (0, 5, 15, 30)
TRAIN_SEEDS = (137, 251)
SCENARIOS = tuple(range(90500, 90508))
TRAIN_SCENES = tuple(range(410000, 410016))
ANCHORS = {0: "CB_L5", 5: "CB_L5", 15: "CB_L5", 30: "NC"}
METHODS = {
    "prior": {"label": "prior", "backbone": None},
    "tf": {"label": "prior_tf5", "backbone": "transformer"},
    "mlp": {"label": "prior_mlp5", "backbone": "track_mlp"},
}
CANDIDATE_COUNT = 8
SAMPLED_CANDIDATES = 6
TEMPERATURE = 5.0
DECISION_STEPS = 200
DECISION_SEED = 137
CSV_FIELDS = (
    "method", "backbone", "speed", "train_seed", "scenario", "rate_mbps",
    "anchor_selected_fraction", "anchor_ue_fraction", "decisions", "joint_candidates",
    "decision_seconds_mean", "decision_seconds_max", "env_step_seconds_total",
    "digest", "digest_ok", "reused_across_training_seeds",
)
SOURCE_FILES = (
    "scripts/evaluate_paper_actor_proposals.py",
    "scripts/probe_radio_prior_policy.py",
    "scripts/probe_paper_causal_channel_search.py",
    "scripts/diagnose_paper_joint_search.py",
    "scripts/probe_paper_actor_history.py",
    "scripts/probe_teacher_information.py",
    "scripts/probe_causal_score_regression.py",
    "evaluate_iicms.py",
    "run_mobile_study.py",
    "envs/paper_torch.py",
    "envs/physical_downlink.py",
)


class ProposalError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ProposalError(message)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProposalError(f"cannot read {path}: {error}") from error


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Pure candidate helpers (unit-testable, no environment/GPU dependency)
# ---------------------------------------------------------------------------
def argmax_with_anchor(scores: np.ndarray, anchor_index: int) -> np.ndarray:
    """Per-UE argmax with the calibrated anchor preferred on ties."""
    scores = np.asarray(scores, dtype=np.float64)
    require(scores.ndim == 2 and scores.shape[0] > 0, "proposer scores must be [UEs, actions]")
    require(0 <= int(anchor_index) < scores.shape[1], "anchor index outside the action range")
    winners = scores.argmax(axis=1)
    top = scores.max(axis=1)
    tied = scores >= (top[:, None] - 1e-12)
    anchor_tied = tied[:, int(anchor_index)]
    winners = np.where(anchor_tied, int(anchor_index), winners)
    return winners.astype(np.int64)


def softmax_sample(scores: np.ndarray, uniforms: np.ndarray,
                   anchor_index: int | None = None) -> np.ndarray:
    """Inverse-CDF categorical sample of one joint profile; optional anchor tie."""
    scores = np.asarray(scores, dtype=np.float64)
    uniforms = np.asarray(uniforms, dtype=np.float64)
    require(scores.ndim == 2 and uniforms.shape == (scores.shape[0],),
            "one uniform per UE is required for a profile")
    require(np.all((uniforms >= 0.0) & (uniforms < 1.0)), "uniforms must be in [0,1)")
    shifted = scores / TEMPERATURE
    shifted = np.exp(shifted - shifted.max(axis=1, keepdims=True))
    probabilities = shifted / shifted.sum(axis=1, keepdims=True)
    cumulative = np.cumsum(probabilities, axis=1)
    actions = (uniforms[:, None] > cumulative).sum(axis=1)
    return np.clip(actions, 0, scores.shape[1] - 1).astype(np.int64)


def build_candidates(scores: np.ndarray, uniforms: np.ndarray, anchor_index: int) -> np.ndarray:
    """Anchor + argmax + six independent samples, exactly eight joint profiles."""
    scores = np.asarray(scores, dtype=np.float64)
    uniforms = np.asarray(uniforms, dtype=np.float64)
    require(scores.ndim == 2 and scores.shape[0] > 0, "proposer scores must be [UEs, actions]")
    require(uniforms.shape == (SAMPLED_CANDIDATES, scores.shape[0]),
            "expected six uniform vectors matching the UE count")
    profiles = [np.full(scores.shape[0], int(anchor_index), dtype=np.int64)]
    profiles.append(argmax_with_anchor(scores, anchor_index))
    for row in uniforms:
        profiles.append(softmax_sample(scores, row, anchor_index))
    result = np.stack(profiles)
    require(result.shape == (CANDIDATE_COUNT, scores.shape[0]), "candidate count must be eight")
    return result


def select_candidate(candidate_scores: np.ndarray, anchor_index: int = 0) -> int:
    """Select the highest estimated rate; ties always prefer the anchor."""
    scores = np.asarray(candidate_scores, dtype=np.float64).reshape(-1)
    require(scores.size == CANDIDATE_COUNT, "exactly eight candidate scores are required")
    require(np.all(np.isfinite(scores)), "candidate scores must be finite")
    require(0 <= int(anchor_index) < scores.size, "anchor candidate index outside range")
    anchor_score = scores[int(anchor_index)]
    if anchor_score >= float(scores.max()) - 1e-9:
        return int(anchor_index)
    return int(scores.argmax())


def score_candidate_table(profiles: np.ndarray, scorer) -> np.ndarray:
    """Deterministic candidate-score adapter used by the real GPU scorer and tests."""
    values = np.asarray(scorer(profiles), dtype=np.float64).reshape(-1)
    require(values.size == len(profiles), "scorer returned the wrong number of candidate scores")
    require(np.all(np.isfinite(values)), "candidate scores must be finite")
    return values


# ---------------------------------------------------------------------------
# Inputs, source/config fingerprints
# ---------------------------------------------------------------------------
def source_manifest() -> dict:
    hashes = {}
    for relative in SOURCE_FILES:
        path = ROOT / relative
        require(path.is_file(), f"missing referenced source file: {relative}")
        hashes[relative] = sha256_file(path)
    tree = hashlib.sha256()
    for relative, digest in sorted(hashes.items()):
        tree.update(relative.encode("utf8"))
        tree.update(digest.encode("ascii"))
    return {"files": hashes, "tree_sha256": tree.hexdigest()}


def config_payload(panel: Path, teacher: Path, regression: Path, device: str,
                   speeds: tuple[int, ...], seeds: tuple[int, ...],
                   scenarios: tuple[int, ...], methods: tuple[str, ...]) -> dict:
    return {
        "experiment": "paper_actor_proposals",
        "version": EXPERIMENT_VERSION,
        "panel": panel.relative_to(ROOT).as_posix() if panel.is_relative_to(ROOT) else str(panel),
        "teacher_data": teacher.relative_to(ROOT).as_posix() if teacher.is_relative_to(ROOT) else str(teacher),
        "regression": regression.relative_to(ROOT).as_posix() if regression.is_relative_to(ROOT) else str(regression),
        "device": device,
        "speeds": list(speeds), "train_seeds": list(seeds), "scenarios": list(scenarios),
        "methods": list(methods), "anchors": ANCHORS,
        "candidate_count": CANDIDATE_COUNT, "sampled_candidates": SAMPLED_CANDIDATES,
        "temperature": TEMPERATURE, "decision_steps": DECISION_STEPS,
        "decision_seed": DECISION_SEED,
        "candidate_rule": "anchor + proposer argmax + 6 inverse-CDF softmax(score/5) samples",
        "channel_rule": "8 synthetic gain/rho pairs from the arrived report; same random index for all proposers",
        "center_rule": "mean initial-policy logits over causal_teacher_training_v1 training observations only",
        "selection_rule": "highest mean synthetic-channel delivered rate; anchor wins ties",
    }


def parse_int_list(text: str, allowed: tuple[int, ...], name: str) -> tuple[int, ...]:
    values = tuple(int(part) for part in text.split(",") if part.strip())
    require(values and all(value in allowed for value in values), f"unsupported {name}: {text}")
    return tuple(dict.fromkeys(values))


# ---------------------------------------------------------------------------
# Environment/network/prior utilities
# ---------------------------------------------------------------------------
def make_env(evaluation: dict, scene: int, digest: str | None = None):
    from argparse import Namespace

    from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest

    env = IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**(evaluation["config"] | {"seed": int(scene)})))
    observations = env.reset()
    actual = initial_state_digest(env)
    if digest is not None:
        require(actual == digest, f"initial-state digest mismatch at scene {scene}")
    return env, observations, actual


def initial_digest(env) -> str:
    from evaluate_iicms import initial_state_digest
    return initial_state_digest(env)


def load_actor_network(env, evaluation: dict):
    from scripts.probe_paper_actor_history import shared_network
    return shared_network(env, evaluation)


def prior_scores(env, observations: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Frozen causal prior, exactly as probe_radio_prior_policy computes it."""
    from scripts.probe_causal_score_regression import observed
    from scripts.probe_teacher_information import report_features

    local = observed(observations)
    extra = report_features(env.env).reshape(len(observations), -1)
    features = np.concatenate([local, extra], axis=1)
    scores = features @ weights + bias
    require(scores.shape == (len(observations), 9), "unexpected prior score shape")
    require(np.all(np.isfinite(scores)), "prior scores contain non-finite values")
    return scores.astype(np.float64)


def teacher_center(net, teacher: Path, speed: int) -> np.ndarray:
    """Fixed center of the initial proposer over teacher training observations only."""
    tensors = []
    for scene in TRAIN_SCENES:
        path = teacher / f"v{speed}" / f"s{scene}.npz"
        require(path.is_file(), f"missing teacher observation: {path.relative_to(ROOT)}")
        with np.load(path, allow_pickle=False) as payload:
            tensors.append(torch.as_tensor(payload["obs"], dtype=torch.float32))
    observations = torch.cat(tensors).reshape(-1, 64)
    with torch.no_grad():
        logits = net(observations)
    center = logits.mean(dim=0).detach().numpy()
    require(center.shape == (9,), "unexpected teacher center shape")
    return center


def anchor_action(env, anchor_name: str) -> int:
    from evaluate_iicms import resolve_fixed_action
    return int(resolve_fixed_action(env, anchor_name)[1])


def action_menu(core):
    from scripts.probe_paper_causal_channel_search import action_menu as menu
    return menu(core)


def draw_channels(report, antennas: int, count: int, rng):
    from scripts.probe_paper_causal_channel_search import draw_channels as draw
    return draw(report, antennas, count, rng)


def score_profiles(core, menu, profiles: np.ndarray, estimates, realized, device: str) -> np.ndarray:
    """GPU-batched delivered-rate estimate for candidate profiles."""
    from envs.paper_torch import paper_radio_slots

    users = np.arange(core.agent_num)
    mode, serving, protect = menu
    samples = len(estimates)
    batch = len(profiles)
    outputs = paper_radio_slots(
        np.tile(estimates, (batch, 1, 1, 1)),
        np.tile(realized, (batch, 1, 1, 1)),
        np.repeat(mode[profiles, users], samples, axis=0),
        np.repeat(serving[profiles, users], samples, axis=0),
        np.repeat(protect[profiles, users], samples, axis=0),
        np.tile(core._radio.capacity, (batch * samples, 1)),
        core._radio.power, core._radio.noise, core._radio.bandwidth,
        core._radio.params.paper_xi, device)
    return outputs[5].sum(axis=1).reshape(batch, samples).mean(axis=1) / 1e6


# ---------------------------------------------------------------------------
# Episode
# ---------------------------------------------------------------------------
def evaluate_episode(method: str, speed: int, train_seed: int, scene: int, evaluation: dict,
                     anchors: dict, weights: np.ndarray, bias: np.ndarray, net, center,
                     device: str, expected_digest: str) -> dict:
    env, observations, digest = make_env(evaluation, scene, expected_digest)
    require(digest == expected_digest, "digest changed during environment reset")
    anchor = anchor_action(env, anchors[speed])
    rates, anchor_selected, anchor_ue, decision_seconds, step_seconds = [], 0, [], [], 0.0
    for step in range(DECISION_STEPS):
        decision_start = time.perf_counter()
        menu = action_menu(env.env)
        obs = np.asarray(observations, dtype=np.float32)
        prior = prior_scores(env, obs, weights, bias)
        if method == "prior":
            proposer = prior
        else:
            with torch.no_grad():
                logits = net(torch.as_tensor(obs)).numpy().astype(np.float64)
            require(logits.shape == prior.shape, "proposer logits do not match prior shape")
            proposer = prior + TEMPERATURE * (logits - center)

        # Common random-index channel draws and sampling uniforms for all proposers.
        channel_rng = np.random.default_rng(np.random.SeedSequence([speed, scene, step, 23]))
        report = env.env._radio_report
        estimates, realized = draw_channels(report, env.env.antennas_per_ap,
                                            CANDIDATE_COUNT, channel_rng)
        sample_rng = np.random.default_rng(np.random.SeedSequence([speed, scene, step, 19]))
        uniforms = sample_rng.random((SAMPLED_CANDIDATES, env.num_agent))
        profiles = build_candidates(proposer, uniforms, anchor)
        candidate_scores = score_candidate_table(
            profiles, lambda p: score_profiles(env.env, menu, p, estimates, realized, device))
        chosen = select_candidate(candidate_scores, anchor_index=0)
        selected = profiles[chosen]
        decision_seconds.append(time.perf_counter() - decision_start)
        anchor_selected += int(chosen == 0)
        anchor_ue.append(float(np.mean(selected == anchor)))
        start = time.perf_counter()
        observations, rewards, _, infos = env.step(np.eye(9, dtype=np.float32)[selected])
        applied = env.env._radio.schedule
        for planned, executed in zip(menu, (applied.mode, applied.serving, applied.protect), strict=True):
            np.testing.assert_array_equal(planned[selected, np.arange(env.num_agent)], executed)
        step_seconds += time.perf_counter() - start
        rates.append(sum(info["inst_rate"] for info in infos) / 1e6)
    return {
        "method": method,
        "backbone": METHODS[method]["backbone"] or "",
        "speed": speed,
        "train_seed": train_seed,
        "scenario": scene,
        "rate_mbps": float(np.mean(rates)),
        "anchor_selected_fraction": float(anchor_selected / DECISION_STEPS),
        "anchor_ue_fraction": float(np.mean(anchor_ue)),
        "decisions": DECISION_STEPS,
        "joint_candidates": CANDIDATE_COUNT,
        "decision_seconds_mean": float(np.mean(decision_seconds)),
        "decision_seconds_max": float(np.max(decision_seconds)),
        "env_step_seconds_total": float(step_seconds),
        "digest": digest,
        "digest_ok": True,
        "reused_across_training_seeds": False,
    }


# ---------------------------------------------------------------------------
# Resume-safe append/state handling
# ---------------------------------------------------------------------------
def load_existing(csv_path: Path) -> dict:
    if not csv_path.is_file():
        return {}
    with csv_path.open("r", newline="", encoding="utf8") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == list(CSV_FIELDS), "existing proposals.csv has a different schema")
        rows = list(reader)
    keys = {}
    for row in rows:
        key = cell_key(row["method"], row["backbone"], int(row["speed"]),
                       int(row["train_seed"]), int(row["scenario"]))
        require(key not in keys, f"duplicate cell in existing proposals.csv: {key}")
        keys[key] = row
    return keys


def cell_key(method: str, backbone: str, speed: int, seed: int, scenario: int) -> str:
    return f"{method}|{backbone or 'none'}|{speed}|{seed}|{scenario}"


def append_row(csv_path: Path, row: dict) -> None:
    new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def write_summary(csv_path: Path, summary_path: Path) -> None:
    if not csv_path.is_file():
        return
    with csv_path.open("r", newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    grouped, prior_groups = {}, {}
    for row in rows:
        key = (row["method"], row["backbone"], int(row["speed"]), int(row["train_seed"]))
        grouped.setdefault(key, []).append(row)
        if row["method"] == "prior":
            prior_groups.setdefault((int(row["speed"]), int(row["train_seed"])), []).append(
                float(row["rate_mbps"]))
    prior_means = {key: float(np.mean(values)) for key, values in prior_groups.items()}
    result = []
    for (method, backbone, speed, seed), group in sorted(grouped.items()):
        mean = float(np.mean([float(row["rate_mbps"]) for row in group]))
        anchor = float(np.mean([float(row["anchor_selected_fraction"]) for row in group]))
        baseline = prior_means.get((speed, seed))
        result.append({
            "method": method, "backbone": backbone, "speed": speed, "train_seed": seed,
            "scenarios": len(group), "mean_rate_mbps": f"{mean:.6f}",
            "prior_mean_rate_mbps": "" if baseline is None else f"{baseline:.6f}",
            "delta_vs_prior_mbps": "" if baseline is None else f"{mean - baseline:+.6f}",
            "mean_anchor_selected_fraction": f"{anchor:.6f}",
        })
    if result:
        with summary_path.open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--teacher-data", required=True, type=Path)
    parser.add_argument("--regression", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--speeds", default=",".join(str(value) for value in SPEEDS))
    parser.add_argument("--train-seeds", default=",".join(str(value) for value in TRAIN_SEEDS))
    parser.add_argument("--scenarios", default=",".join(str(value) for value in SCENARIOS))
    parser.add_argument("--methods", default=",".join(METHODS))
    args = parser.parse_args(argv)
    try:
        torch.set_num_threads(1)
        panel = args.panel.resolve()
        teacher = args.teacher_data.resolve()
        regression = args.regression.resolve()
        output = args.out.resolve()
        speeds = parse_int_list(args.speeds, SPEEDS, "speed")
        seeds = parse_int_list(args.train_seeds, TRAIN_SEEDS, "training seed")
        scenarios = parse_int_list(args.scenarios, SCENARIOS, "scenario")
        method_names = tuple(part.strip() for part in args.methods.split(",") if part.strip())
        require(method_names and all(name in METHODS for name in method_names),
                f"unsupported methods: {args.methods}")
        require(panel.is_dir() and teacher.is_dir() and regression.is_dir(),
                "panel, teacher-data and regression must be existing directories")
        if args.device == "cuda":
            require(torch.cuda.is_available(), "CUDA requested but unavailable")
        output.mkdir(parents=True, exist_ok=True)
        config = config_payload(panel, teacher, regression, args.device, speeds, seeds,
                                scenarios, method_names)
        source = source_manifest()
        config_hash = hashlib.sha256(
            json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf8")).hexdigest()
        registration_path = output / "registration.json"
        state_path = output / "state.json"
        csv_path = output / "proposals.csv"
        summary_path = output / "summary.csv"
        if registration_path.exists():
            old = read_json(registration_path)
            require(int(old.get("version", -1)) == EXPERIMENT_VERSION, "experiment version mismatch")
            require(old.get("config_hash") == config_hash, "refuse to mix a different configuration")
            require((old.get("source") or {}).get("tree_sha256") == source["tree_sha256"],
                    "refuse to mix a different source version")
        else:
            write_json(registration_path, {
                "version": EXPERIMENT_VERSION,
                "config": config,
                "config_hash": config_hash,
                "source": source,
                "anchors": {str(key): value for key, value in ANCHORS.items()},
                "teacher_registration": (teacher / "registration.json").relative_to(ROOT).as_posix(),
                "regression_files": {str(value): sha256_file(regression / f"score_v{value}_extra1.npz")
                                     for value in speeds},
            })
        completed = {}
        if state_path.exists():
            old_state = read_json(state_path)
            require(int(old_state.get("version", -1)) == EXPERIMENT_VERSION,
                    "state version mismatch")
            require(old_state.get("config_hash") == config_hash, "state config mismatch")
            require(old_state.get("source_hash") == source["tree_sha256"], "state source mismatch")
            completed = {str(key): True for key in old_state.get("completed", [])}
        existing = load_existing(csv_path)
        completed.update(existing)
        reference_by_speed = {}

        def remember(row: dict) -> None:
            key = cell_key(row["method"], row["backbone"], int(row["speed"]),
                           int(row["train_seed"]), int(row["scenario"]))
            append_row(csv_path, row)
            existing[key] = row
            completed[key] = True
            write_json(state_path, {
                "version": EXPERIMENT_VERSION, "config_hash": config_hash,
                "source_hash": source["tree_sha256"], "completed": sorted(completed),
            })
            write_summary(csv_path, summary_path)

        teacher_registration = read_json(teacher / "registration.json")
        anchors = {int(key): value for key, value in (teacher_registration.get("anchors") or ANCHORS).items()}
        for speed in speeds:
            require(speed in anchors, f"teacher registration lacks anchor for speed {speed}")
            evaluation = read_json(panel / f"v{speed}" / "transformer_s137" / "evaluation.json")
            require(evaluation.get("evaluation_seeds") == list(SCENARIOS),
                    "reference panel scenarios differ from 90500-90507")
            reference_by_speed[speed] = {
                int(scene["scenario_seed"]): scene for scene in evaluation["scenarios"]}
        prior_cache = {}
        for method in method_names:
            backbone = METHODS[method]["backbone"]
            for speed in speeds:
                needed = [(seed, scene) for seed in seeds for scene in scenarios
                          if cell_key(method, backbone or "", speed, seed, scene) not in completed]
                if not needed:
                    continue
                weights_path = regression / f"score_v{speed}_extra1.npz"
                with np.load(weights_path, allow_pickle=False) as payload:
                    weights, bias = payload["weights"].astype(np.float64), payload["bias"].astype(np.float64)
                for seed in seeds:
                    cells = [(scene) for s, scene in needed if s == seed]
                    if not cells:
                        continue
                    evaluation = read_json(panel / f"v{speed}" /
                                           f"{backbone or 'transformer'}_s{seed}" / "evaluation.json")
                    environment, _, _ = make_env(evaluation, scenarios[0])
                    net = None if method == "prior" else load_actor_network(environment, evaluation)
                    center = None if method == "prior" else teacher_center(net, teacher, speed)
                    for scene in cells:
                        key = cell_key(method, backbone or "", speed, seed, scene)
                        if key in completed:
                            continue
                        if method == "prior" and (speed, scene) in prior_cache:
                            row = dict(prior_cache[speed, scene])
                            row["train_seed"] = seed
                            row["reused_across_training_seeds"] = True
                        else:
                            expected = reference_by_speed[speed][scene]["initial_state_digest"]
                            row = evaluate_episode(
                                method, speed, seed, scene, evaluation, anchors,
                                weights, bias, net, center, args.device, expected)
                            if method == "prior":
                                prior_cache[speed, scene] = dict(row)
                            else:
                                require(not row["reused_across_training_seeds"],
                                        "only prior may be reused across seeds")
                        remember(row)
                        print(f"{method} v{speed} s{seed} scene{scene} "
                              f"rate={row['rate_mbps']:.3f} anchor={row['anchor_selected_fraction']:.3f}",
                              flush=True)
        write_summary(csv_path, summary_path)
        write_json(state_path, {
            "version": EXPERIMENT_VERSION, "config_hash": config_hash,
            "source_hash": source["tree_sha256"], "completed": sorted(completed),
        })
        print(f"wrote {len(existing)} cells to {output}")
        return 0
    except ProposalError as error:
        print(f"[actor-proposals] ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
