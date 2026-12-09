"""Select a coordinate search budget on calibration scenes and score the development panel."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import execute, read, write
from run_paper_mobile import OUT, SPEEDS


def cell(folder, speed, rounds, first_seed):
    fixed_dir = "fixed_dev_ff8d8a0" if first_seed == 90500 else "baseline_calibration_v1"
    reference = read(OUT / fixed_dir / f"v{speed}" / "NC/evaluation.json")
    run = Path(reference["run_dir"])
    directory = folder / f"s{first_seed}_v{speed}_r{rounds}"
    path = directory / (run.name + ".json")
    if not path.exists():
        execute("evaluate_iicms.py", dict(run_dir=run, baseline_policy="greedy", greedy_rounds=rounds,
            episodes=8, horizon=200, seed_start=first_seed, phase="validation", device="cpu",
            out=directory), [], directory / "eval.log")
    result = read(path)
    assert result["policy_type"] == "causal_coordinate_greedy" and result["greedy_rounds"] == rounds
    assert result["objective_seconds"] == 100 and result["evaluation_seeds"] == list(range(first_seed,first_seed+8))
    assert result["evaluation_protocol"]["test_protocol_id"] == reference["evaluation_protocol"]["test_protocol_id"]
    for sample, ref in zip(result["scenarios"], reference["scenarios"], strict=True):
        assert sample["initial_state_digest"] == ref["initial_state_digest"]
        assert 270*200 <= sample["greedy_candidate_evaluations"] <= 270*rounds*200
    summary = dict(speed=speed, rounds=rounds, seed_start=first_seed, mean_mbps=result["sum_rate_mbps"],
        ms_per_decision=sum(r["decision_seconds"] for r in result["scenarios"])*1000/1600,
        candidates_per_decision=sum(r["greedy_candidate_evaluations"] for r in result["scenarios"])/1600,
        mode_share=result["mode_share"], evaluation=str(path))
    print(json.dumps(summary), flush=True)
    return summary


def main():
    folder = OUT / "greedy_calibration_v1"
    write(folder/"registration.json", dict(speeds=SPEEDS, round_candidates=[1,2], horizon=200,
          calibration=list(range(90600,90608)), development=list(range(90500,90508)),
          selection="highest calibration mean Mbps at each speed, ties choose fewer rounds"))
    selected = []
    for speed in SPEEDS:
        options = [cell(folder,speed,budget,90600) for budget in (1,2)]
        winner = max(options,key=lambda row:(row["mean_mbps"],-row["rounds"]))
        selected.append(dict(calibration=options,development=cell(folder,speed,winner["rounds"],90500)))
        write(folder/"progress.json",selected)
    write(folder/"summary.json",selected)


if __name__ == "__main__":
    main()
