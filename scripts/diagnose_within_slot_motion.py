"""Measure within-slot large-scale drift with unchanged fading, beams and scheduling."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
from evaluate_iicms import initial_state_digest, resolve_fixed_action
from run_mobile_study import read
from scripts.diagnose_paper_action_ceiling import replay
from scripts.train_paper_interference_feedback import ANCHORS, configure


def scene_result(evaluation, scene, anchor):
    env, _ = configure(evaluation, scene["scenario_seed"])
    if initial_state_digest(env) != scene["initial_state_digest"]:
        raise ValueError("Scenario initialization differs")
    core = env.env
    radio = core._radio
    indices = np.full(env.num_agent, resolve_fixed_action(env, anchor)[1])
    actions = np.eye(9)[indices]
    original = radio.channel_pair
    captured = {}

    def capture(start, end):
        estimate, actual = original(start, end)
        ratio = (end / start) ** (radio.age_s[:, None] / radio.step_s)
        captured["ratio"] = ratio
        captured["pair"] = estimate, actual / np.sqrt(ratio[..., None])
        return estimate, actual

    radio.channel_pair = capture
    errors, db, rates, report_lags = [], [], [], []
    for _ in range(200):
        report_lags.append(radio.time - core._radio_report.measured_at)
        _, _, _, info = env.step(actions)
        measured = sum(item["inst_rate"] for item in info) / 1e6
        frozen = replay(core, captured["pair"], radio.schedule).sum()
        rates.append(measured)
        errors.append(measured - frozen)
        db.append(np.abs(10 * np.log10(captured["ratio"])))
    np.testing.assert_allclose(np.mean(rates), scene["sum_rate_mbps"], rtol=1e-10)
    return dict(speed=evaluation["config"]["ue_speed"], scenario=scene["scenario_seed"],
                csi_age_ms=1000*radio.age_s.mean(), max_report_age_s=max(report_lags),
                initial_digest=scene["initial_state_digest"], mean_rate_mbps=np.mean(rates),
                mean_rate_difference_mbps=np.mean(errors), mean_abs_slot_difference_mbps=np.mean(np.abs(errors)),
                p95_link_abs_change_db=np.percentile(db, 95))


def main():
    data = ROOT / "analysis_outputs/paper_mobile/fixed_dev_ff8d8a0"
    out = ROOT / "reports/paper-mobile/development/within-slot-motion.csv"
    with out.open("w", newline="") as stream:
        writer = None
        for speed, anchor in ANCHORS.items():
            evaluation = read(data / f"v{speed}/{anchor}/evaluation.json")
            if evaluation["evaluation_phase"] != "validation" or evaluation["evaluation_seeds"] != list(range(90500,90508)):
                raise ValueError("Unexpected development panel")
            for scene in evaluation["scenarios"]:
                row = scene_result(evaluation, scene, anchor)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            print(speed, flush=True)


if __name__ == "__main__":
    main()
