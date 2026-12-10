"""Offline unilateral, one-step oracle margin around a calibrated fixed action."""
from argparse import Namespace
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest, resolve_fixed_action
from envs.paper_downlink import paper_beams, feasible_rates
from envs.physical_downlink import Schedule, downlink_links


def replay(core, pair, schedule):
    estimate, actual = pair
    radio = core._radio
    beams = paper_beams(estimate, schedule, radio.power, radio.noise)
    _, _, sinr, _ = downlink_links(actual, beams, radio.noise, 'power')
    air = radio.bandwidth * np.log2(1 + sinr)
    rates, *_ = feasible_rates(air, schedule.serving, radio.capacity, radio.params.paper_xi)
    return rates / 1e6


def inspect_scene(evaluation, scene, baseline):
    env = IICMSMobileDiscreteActionEnv()
    seed = scene["scenario_seed"]
    env.configure(Namespace(**(evaluation["config"] | {"seed": seed})))
    env.reset()
    assert initial_state_digest(env) == scene["initial_state_digest"]
    core = env.env
    radio = core._radio
    draw = radio.channel_pair
    pair = None

    def capture(start, end):
        nonlocal pair
        pair = draw(start, end)
        return pair

    radio.channel_pair = capture
    names = core.action_names
    anchor = resolve_fixed_action(env, baseline)[1]
    actions = np.full(env.num_agent, anchor)
    encoded = np.eye(len(names), dtype=np.float32)[actions]
    probe_rng = np.random.default_rng(2000000 + seed)
    mean_rates, rows = [], []
    for step in range(200):
        probe = step % 20 == 19
        if probe:
            ue = int(probe_rng.integers(env.num_agent))
            schedules = []
            for candidate in range(len(names)):
                profile = actions.copy()
                profile[ue] = candidate
                modes = [core.joint_actions[i][0] for i in profile]
                schedules.append(Schedule.from_clusters(modes, core._clusters_for_actions(profile), core.ap_num))
        _, _, _, infos = env.step(encoded)
        observed = np.array([info["inst_rate"] for info in infos]) / 1e6
        mean_rates.append(observed.sum())
        if probe:
            options = [replay(core, pair, schedule) for schedule in schedules]
            np.testing.assert_allclose(options[anchor], observed, atol=1e-9, rtol=1e-10)
            scores = np.sum(options, axis=1)
            best = int(np.argmax(scores))
            rows.append(dict(speed=evaluation["config"]["ue_speed"], seed=seed, step=step,
                             ue=ue, anchor=baseline, winner=names[best],
                             anchor_mbps=scores[anchor], oracle_gain_mbps=scores[best]-scores[anchor],
                             **{name: score for name, score in zip(names, scores, strict=True)}))
    np.testing.assert_allclose(np.mean(mean_rates), scene["sum_rate_mbps"], atol=1e-8, rtol=1e-10)
    return rows


def main():
    out = ROOT / "analysis_outputs/paper_mobile"
    with (out / "baseline_calibration_v1/selection.csv").open(encoding="utf-8-sig") as f:
        anchors = {int(r["speed"]): r["selected_action"] for r in csv.DictReader(f)}
    rows = []
    for speed, anchor in sorted(anchors.items()):
        fixed = out / "fixed_dev_ff8d8a0" / f"v{speed}" / anchor / "evaluation.json"
        evaluation = json.loads(fixed.read_text(encoding="utf-8-sig"))
        assert evaluation["evaluation_seeds"] == list(range(90500, 90508))
        for scene in evaluation["scenarios"]:
            rows.extend(inspect_scene(evaluation, scene, anchor))
    assert len(rows) == 320
    path = out / "action_ceiling_v1"
    path.mkdir(exist_ok=True)
    with (path / "paired_probes.csv").open("w", newline="", encoding="utf-8") as output:
        w = csv.DictWriter(output, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for v in sorted(anchors):
        values = [r["oracle_gain_mbps"] for r in rows if r["speed"] == v]
        print(v, anchors[v], len(values), "mean unilateral oracle gain (Mbps)", np.mean(values))


if __name__ == "__main__":
    main()
