"""Paired 9,600/19,200-step budget sensitivity of the frozen initial sequential decoder.

The 9,600-step cells train from scratch with the registration produced by
``scripts.confirm_sequential_decoder.protocol()`` on development scenes 90500-90507
(``validation``).  Each 19,200-step cell restores the exact optimizer, environment and RNG
state saved by the matching 9,600-step run, and both budgets are decoded by the frozen
initial sequential decoder.  Only this pair is compared; the decoder itself is not refitted,
selected, or tuned here.

Usage from the repository root::

    python scripts/compare_sequential_budgets.py freeze
    python scripts/compare_sequential_budgets.py run --jobs 1
    python scripts/compare_sequential_budgets.py report

``freeze`` records the budget pair, frozen method and code digests and never overwrites a
different registration.  ``run`` re-verifies the frozen registration before and after every
training cell and reuses verified caches, so an interrupted run continues from finished
cells.  ``report`` writes the paired development report under
``reports/paper-mobile/development/sequential-budget`` and reads the independent confirmation
panel or its weights never.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from run_mobile_study import read, write
from run_paper_mobile import OUT, run_cell
from scripts.confirm_sequential_decoder import decoded_panel, protocol, save_exclusive
from scripts.extend_paper_credit_budget import curve
from scripts.report_paper_pairs import compute

STUDY = OUT / "sequential_budget_dev"
REPORT = ROOT / "reports/paper-mobile/development/sequential-budget"
DECODER_LOCK = ROOT / "reports/paper-mobile/sequential-confirmation/freeze.json"
UPSTREAM_FREEZE = ROOT / "reports/paper-mobile/confirmation-92f8eaafc694/freeze.json"
ACTORS = ("track_mlp", "transformer")
SPEEDS = (0, 5, 15, 30)
SEEDS = (137, 251)
SCENES = tuple(range(90500, 90508))
BUDGETS = {"from_scratch": 9600, "resume": 19200}
FOLDERS = {"from_scratch": "from_scratch_9600", "resume": "resume_19200"}
PREFIXES = {"from_scratch": "seq_budget_dev_9600", "resume": "seq_budget_dev_19200"}
STAGE = "dev"
PHASE = "validation"
HORIZON = 200
DECISION_STEPS = 200
OBJECTIVE_SECONDS = 100.0
CONTINUATION_DIFFERENCES = ["experiment_name", "num_env_steps", "resume_training_state"]
DECODER_FIELDS = ("policy", "order_rng", "logit_scale", "anchors", "teacher_training_scenes",
                  "teacher_sha256", "ridge_archive_sha256", "shared_teacher_cost", "calibration")
PROCEDURE = (
    "Freeze the current ``confirm_sequential_decoder.protocol()`` register, the 9,600/19,200 budget pair, "
    "the development validation panel 90500-90507, and SHA-256 digests of the code and decoder archives. "
    "A different existing registration is never overwritten.",
    "For every one of the 16 (architecture, training seed, speed) cells, train from scratch for 9,600 "
    "environment steps with the frozen ``common | settings[actor]`` through ``run_paper_mobile.run_cell`` "
    "and persist the final training state.",
    "Decode each 9,600-step policy with the frozen initial sequential decoder on the eight development "
    "scenes (200 decision slots of 0.5 s) and cache the per-scenario delivered JT-deduplicated rate.",
    "Restore ``models/training_state.pt`` (optimizer, environment snapshot and RNG) and continue the same "
    "cell to 19,200 environment steps with no other setting changed.",
    "Verify that the complete logged training curve up to 9,600 steps is a row-exact prefix of the "
    "19,200-step curve, that the resumed configuration differs only in the experiment name, the step "
    "budget and the resume path, and that both evaluations share one test-protocol id.",
    "Decode the 19,200-step policy on the same eight scenarios and pair the budgets by architecture, "
    "training seed, speed and scenario.",
    "Report per-seed/scenario before-and-after rates, paired bootstrap intervals over whole training "
    "seeds and scenarios with shared draws across speeds, and the recorded checks and limitations.",
)
LIMITATIONS = (
    "Development evidence only: scenes 90500-90507 and training seeds 137/251 were already used for "
    "development. No independent confirmation panel, blind-test evaluation or confirmation-selected "
    "weight is read, and these results are not a confirmation of any hypothesis.",
    "Two training seeds and eight scenarios per speed. The paired interval resamples whole training seeds "
    "and scenarios, so it describes this registered panel and seed set rather than a population of "
    "training runs; narrow intervals on two seeds are not evidence of a resolved budget effect.",
    "The decoder is frozen: causal ridge archive, fixed per-speed anchor, greedy conditional decoding and "
    "teacher-scene centering. Only the 9,600/19,200-step actor network enters the decoder scores, so this "
    "measures the frozen pipeline's sensitivity to budget, not decoder retraining or checkpoint selection.",
    "The 19,200-step policy is one exact continuation of the 9,600-step policy. The check is a row-exact "
    "logged curve prefix plus resumed-state and configuration identity, not a bitwise replay of every "
    "internal tensor or RNG draw.",
    "The metric is deterministic 100-second delivered team Sum Rate with each JT payload counted once "
    "(deduplicated). It excludes QoS weighting, stochastic execution and wall-clock timing.",
    "Cached cells are reused only after re-verification against the frozen registration. A changed source, "
    "decoder archive or setting requires a fresh study directory; existing locks are never overwritten.",
    "The frozen register was registered on its own panel. This study reuses only ``protocol()`` and the "
    "development teacher/ridge archives; it does not open the independent confirmation scenes.",
)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def registration():
    frozen = protocol()
    missing = [name for name in ("common", "settings", "sources", *DECODER_FIELDS) if name not in frozen]
    if missing:
        raise ValueError(f"Frozen decoder protocol lacks {missing}")
    if frozen.get("steps") != BUDGETS["from_scratch"]:
        raise ValueError(f"The frozen decoder register was calibrated at {frozen.get('steps')} steps, "
                         f"not the registered {BUDGETS['from_scratch']}-step budget")
    common = dict(frozen["common"])
    settings = {}
    for actor in ACTORS:
        if actor not in frozen["settings"]:
            raise ValueError(f"Frozen decoder protocol has no settings for {actor}")
        settings[actor] = dict(frozen["settings"][actor])
        if settings[actor].get("reward_mode") != "team_rate" or not settings[actor].get("paper_share_actor"):
            raise ValueError(f"Frozen {actor} settings are not the matched team-rate paper actor")
    sources = dict(frozen["sources"])
    for path in (Path(__file__).resolve(), ROOT / "scripts/extend_paper_credit_budget.py"):
        name = path.relative_to(ROOT).as_posix()
        value = digest(path)
        if name in sources and sources[name] != value:
            raise ValueError(f"Conflicting source digest for {name}")
        sources[name] = value
    method = {field: frozen[field] for field in DECODER_FIELDS}
    method["decoder_steps"] = frozen.get("steps")
    method["budget_calibration"] = "final checkpoint at the registered budget (9,600 or 19,200); no intermediate selection"
    method["decoded_output"] = ("frozen initial sequential decoder on the budget-trained actor network: "
                                "causal ridge scores plus the centered actor-logit offset, fixed per-speed "
                                "anchor, greedy conditional choices")
    decoder_source = {
        "protocol": "scripts.confirm_sequential_decoder.protocol",
        "frozen_freeze": "reports/paper-mobile/sequential-confirmation/freeze.json",
        "frozen_freeze_sha256": digest(DECODER_LOCK) if DECODER_LOCK.is_file() else None,
        "frozen_freeze_matches_protocol": read(DECODER_LOCK) == frozen if DECODER_LOCK.is_file() else None,
        "upstream_freeze": "reports/paper-mobile/confirmation-92f8eaafc694/freeze.json",
        "upstream_freeze_sha256": digest(UPSTREAM_FREEZE) if UPSTREAM_FREEZE.is_file() else None,
        "teacher_sha256": frozen["teacher_sha256"],
        "ridge_archive_sha256": frozen["ridge_archive_sha256"],
    }
    return {
        "study": "analysis_outputs/paper_mobile/sequential_budget_dev",
        "report": "reports/paper-mobile/development/sequential-budget",
        "budget": {
            "unit": "environment steps",
            "from_scratch": BUDGETS["from_scratch"],
            "resume": BUDGETS["resume"],
            "rule": ("the 19,200-step run restores the exact training_state.pt saved at the final "
                     "9,600-step update; optimizer, environment snapshot and RNG state continue; no "
                     "other setting changes"),
        },
        "panel": {
            "phase": PHASE,
            "scenarios": list(SCENES),
            "speeds": list(SPEEDS),
            "training_seeds": list(SEEDS),
            "actors": list(ACTORS),
            "horizon": HORIZON,
            "decision_steps": DECISION_STEPS,
            "objective_seconds": OBJECTIVE_SECONDS,
            "metric": ("delivered team Sum Rate in Mbps; each JT payload counted once (deduplicated); "
                       "deterministic execution"),
        },
        "common": common,
        "settings": settings,
        "method": method,
        "frozen_panel": {
            "training_seeds": frozen.get("seeds"),
            "scenarios": frozen.get("scenarios"),
            "steps": frozen.get("steps"),
        },
        "folders": dict(FOLDERS),
        "experiment_prefixes": dict(PREFIXES),
        "decoder_source": decoder_source,
        "frozen_sha256": canonical(frozen),
        "code": sources,
        "code_sha256": canonical(sources),
        "procedure": list(PROCEDURE),
        "limitations": list(LIMITATIONS),
        "no_independent_test": ("only development scenes 90500-90507 with evaluation_phase=validation are "
                                "accepted; independent confirmation panels and weights are never read"),
    }


def freeze():
    registration_value = registration()
    for path in (STUDY / "freeze.json", REPORT / "registration.json"):
        if path.is_file() and read(path) != registration_value:
            raise ValueError(f"Existing frozen registration belongs to another study or protocol: {path}")
    save_exclusive(STUDY / "freeze.json", registration_value)
    save_exclusive(REPORT / "registration.json", registration_value)
    return registration_value


def locked():
    paths = (STUDY / "freeze.json", REPORT / "registration.json")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Run `freeze` before `run` or `report`; missing frozen registration: {missing}")
    current = registration()
    for path in paths:
        if read(path) != current:
            raise ValueError(f"Frozen registration differs from the current protocol or code: {path}. "
                             "Use a fresh study directory; existing locks are never overwritten.")
    return current


def experiment_name(budget, actor, speed, seed):
    return f"{PREFIXES[budget]}_v{speed}_{actor}_s{seed}"


def verify_identity(reg, record, actor, speed, seed, budget):
    name = experiment_name(budget, actor, speed, seed)
    steps = BUDGETS[budget]
    config = record["config"]
    expected = dict(reg["common"]) | dict(reg["settings"][actor])
    mismatched = {key: (config.get(key), value) for key, value in expected.items()
                  if config.get(key) != value}
    run_dir = Path(record["run_dir"])
    if (record["evaluation_phase"] != PHASE or list(record["evaluation_seeds"]) != list(SCENES)
            or record["horizon"] != HORIZON or record["objective_seconds"] != OBJECTIVE_SECONDS):
        raise ValueError(f"{name}: evaluation phase, panel or duration mismatch")
    if (config["ue_speed"], config["seed"], config["paper_actor"], config["num_env_steps"]) != (speed, seed, actor, steps):
        raise ValueError(f"{name}: cached cell belongs to another experiment or budget")
    if config.get("experiment_name") != name:
        raise ValueError(f"{name}: experiment name mismatch")
    if mismatched:
        raise ValueError(f"{name}: frozen settings differ: {mismatched}")
    if run_dir.parent.name != name or not run_dir.name.startswith("run"):
        raise ValueError(f"{name}: run directory belongs to another experiment: {run_dir}")
    if [row["scenario_seed"] for row in record["scenarios"]] != list(SCENES):
        raise ValueError(f"{name}: scenario order or panel mismatch")
    if any(row["decision_steps"] != DECISION_STEPS for row in record["scenarios"]):
        raise ValueError(f"{name}: scenario duration mismatch")
    return record


def verify_evaluation(reg, evaluation, actor, speed, seed, budget):
    verify_identity(reg, evaluation, actor, speed, seed, budget)
    name = experiment_name(budget, actor, speed, seed)
    if evaluation.get("independent_test") is not False:
        raise ValueError(f"{name}: refuses an independent test or blind evaluation")
    evaluation_protocol = evaluation["evaluation_protocol"]
    if (evaluation_protocol.get("phase") != PHASE
            or list(evaluation_protocol.get("seeds", ())) != list(SCENES)
            or evaluation_protocol.get("horizon") != HORIZON):
        raise ValueError(f"{name}: evaluation protocol panel mismatch")
    return evaluation


def continuation_state(first):
    state = Path(first["run_dir"]) / "models/training_state.pt"
    if not state.is_file():
        raise ValueError(f"{experiment_name('from_scratch', first['config']['paper_actor'], first['config']['ue_speed'], first['config']['seed'])}: "
                         f"the 9,600-step run saved no exact training state: {state}")
    if first["config"].get("use_linear_lr_decay"):
        raise ValueError("Exact continuation is unavailable when use_linear_lr_decay is set")
    return state


def resumed_from(run_dir, target):
    target = Path(target).resolve()
    current = Path(run_dir).resolve()
    seen = set()
    for _ in range(64):
        if current in seen or not (current / "config.json").is_file():
            return False
        seen.add(current)
        resumed = read(current / "config.json").get("resume_training_state")
        if not resumed:
            return False
        state = Path(str(resumed)).resolve()
        if state == target:
            return True
        if state.name != "training_state.pt" or state.parent.name != "models":
            return False
        current = state.parent.parent
    return False


def resume_checks(actor, speed, seed, first, second):
    name = experiment_name("resume", actor, speed, seed)
    state = continuation_state(first)
    if not resumed_from(second["run_dir"], state):
        raise ValueError(f"{name}: the 19,200-step run does not restore the 9,600-step training state")
    if second["evaluation_protocol"]["test_protocol_id"] != first["evaluation_protocol"]["test_protocol_id"]:
        raise ValueError(f"{name}: evaluation protocol changed between budgets")
    prefix = curve(Path(first["run_dir"]))
    full = curve(Path(second["run_dir"]))
    if (not prefix or prefix[-1][0] != BUDGETS["from_scratch"]
            or not full or full[-1][0] != BUDGETS["resume"]
            or len(full) <= len(prefix) or full[:len(prefix)] != prefix):
        raise ValueError(f"{name}: the resumed curve does not reproduce the complete "
                         f"{BUDGETS['from_scratch']}-step training prefix")
    differences = sorted(key for key in set(first["config"]) | set(second["config"])
                         if first["config"].get(key) != second["config"].get(key))
    if differences != CONTINUATION_DIFFERENCES:
        raise ValueError(f"{name}: budget pair differs in unexpected settings: {differences}")
    first_curve = Path(first["run_dir"]) / "logs/curve.csv"
    second_curve = Path(second["run_dir"]) / "logs/curve.csv"
    if not second_curve.read_bytes().startswith(first_curve.read_bytes()):
        raise ValueError(f"{name}: serialized training-curve prefix differs")
    return {"actor": actor, "speed": speed, "train_seed": seed,
            "prefix_rows": len(prefix), "full_rows": len(full),
            "prefix_last_step": prefix[-1][0], "full_last_step": full[-1][0],
            "config_differences": differences,
            "early_curve_sha256": digest(first_curve), "late_curve_sha256": digest(second_curve)}


def evaluation_cell(reg, actor, speed, seed, budget, extra=None):
    execution = dict(reg["common"]) | dict(reg["settings"][actor])
    if extra:
        execution.update(extra)
    evaluation = run_cell(STUDY / FOLDERS[budget], STAGE, speed, actor, seed, BUDGETS[budget],
                          execution, panel=(SCENES[0], len(SCENES), PHASE),
                          experiment_prefix=PREFIXES[budget])
    return verify_evaluation(reg, evaluation, actor, speed, seed, budget)


def decoded_path(budget, actor, speed, seed):
    return STUDY / FOLDERS[budget] / "decoded" / f"v{speed}" / f"{actor}_s{seed}.json"


def verify_decoded(reg, result, evaluation, actor, speed, seed, budget):
    name = experiment_name(budget, actor, speed, seed)
    verify_identity(reg, result, actor, speed, seed, budget)
    if result["config"] != evaluation["config"]:
        raise ValueError(f"{name}: decoded record used a different training configuration")
    if result["evaluation_protocol"] != evaluation["evaluation_protocol"]:
        raise ValueError(f"{name}: decoded record used a different evaluation protocol")
    if result["run_dir"] != evaluation["run_dir"]:
        raise ValueError(f"{name}: decoded record belongs to another run")
    expected = [(row["scenario_seed"], row["initial_state_digest"]) for row in evaluation["scenarios"]]
    observed = [(row["scenario_seed"], row["initial_state_digest"]) for row in result["scenarios"]]
    if observed != expected:
        raise ValueError(f"{name}: decoded scenarios do not match the evaluation trajectories")
    rates = [row["sum_rate_mbps"] for row in result["scenarios"]]
    if not np.allclose(result["sum_rate_mbps"], np.mean(rates), rtol=1e-10, atol=0.0):
        raise ValueError(f"{name}: decoded mean rate does not match its scenarios")
    return result


def decoded_cell(reg, evaluation, actor, speed, seed, budget):
    path = decoded_path(budget, actor, speed, seed)
    if path.is_file():
        return verify_decoded(reg, read(path), evaluation, actor, speed, seed, budget)
    result = decoded_panel(evaluation)
    verify_decoded(reg, result, evaluation, actor, speed, seed, budget)
    write(path, result)
    return result


def measure(reg, actor, speed, seed):
    if registration() != reg:
        raise RuntimeError("Frozen registration changed before a training cell")
    first = evaluation_cell(reg, actor, speed, seed, "from_scratch")
    early = decoded_cell(reg, first, actor, speed, seed, "from_scratch")
    state = continuation_state(first)
    second = evaluation_cell(reg, actor, speed, seed, "resume", {"resume_training_state": str(state)})
    check = resume_checks(actor, speed, seed, first, second)
    late = decoded_cell(reg, second, actor, speed, seed, "resume")
    if registration() != reg:
        raise RuntimeError("Frozen registration changed during a training cell")
    return early, late, check


def run_stage(jobs):
    if jobs < 1:
        raise ValueError("--jobs must be positive")
    reg = locked()
    tasks = [(actor, speed, seed) for actor in ACTORS for speed in SPEEDS for seed in SEEDS]

    def task(cell):
        actor, speed, seed = cell
        early, late, check = measure(reg, actor, speed, seed)
        print(actor, speed, seed, f"{early['sum_rate_mbps']:.6f}", f"{late['sum_rate_mbps']:.6f}", flush=True)
        return early, late, check

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(task, tasks))
    if registration() != reg:
        raise RuntimeError("Frozen registration changed during the study; discard this study directory")
    print(f"completed {len(results)} budget pairs in {STUDY}", flush=True)
    return results


def training_cost(config):
    # The budget is the treatment. report_paper_pairs.compute normally requires equal training cost;
    # the paired interval is still computed with shared training-seed and scenario draws.
    steps = int(config.get("num_env_steps", -1))
    if steps not in BUDGETS.values():
        raise ValueError(f"Unexpected training budget: {steps}")
    return 0


def load_evaluation(reg, actor, speed, seed, budget):
    path = STUDY / FOLDERS[budget] / f"v{speed}" / f"{actor}_s{seed}" / "evaluation.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing cached evaluation; finish `run` first: {path}")
    return verify_evaluation(reg, read(path), actor, speed, seed, budget)


def load_decoded(reg, evaluation, actor, speed, seed, budget):
    path = decoded_path(budget, actor, speed, seed)
    if not path.is_file():
        raise FileNotFoundError(f"Missing cached decoded panel; finish `run` first: {path}")
    return verify_decoded(reg, read(path), evaluation, actor, speed, seed, budget)


def contrast(reg, actor):
    early, late, curves = {}, {}, {}
    for speed in SPEEDS:
        for seed in SEEDS:
            first = load_evaluation(reg, actor, speed, seed, "from_scratch")
            second = load_evaluation(reg, actor, speed, seed, "resume")
            curves[f"v{speed}_s{seed}"] = resume_checks(actor, speed, seed, first, second)
            early[speed, seed] = load_decoded(reg, first, actor, speed, seed, "from_scratch")
            late[speed, seed] = load_decoded(reg, second, actor, speed, seed, "resume")
    summary, rows = compute(late, early, training_cost=training_cost)
    if (summary["phase"] != PHASE or summary["scenario_seeds"] != list(SCENES)
            or summary["training_seeds"] != list(SEEDS)):
        raise ValueError(f"{actor}: paired report used an unexpected panel")
    per_seed = {}
    for speed in SPEEDS:
        per_seed[str(speed)] = [float(np.mean([row["gain"] for row in rows
                                               if row["speed"] == speed and row["train_seed"] == seed]))
                                for seed in SEEDS]
    summary.update(actor=actor, budget_before=BUDGETS["from_scratch"], budget_after=BUDGETS["resume"],
                   per_seed_change_mbps=per_seed)
    return summary, rows, curves


def render_report(summary):
    pairs = sum(len(group) for group in summary["training_curves"].values())
    lines = [
        "# Frozen initial sequential decoder: 9,600 versus 19,200 training steps",
        "",
        "Development validation panel 90500-90507, training seeds 137 and 251, speeds 0, 5, 15 and 30 m/s, "
        "matched four-frame MLP and Transformer actors. The 19,200-step policy continues the exact 9,600-step "
        "optimizer, environment and RNG state; both budgets are decoded by the frozen initial sequential "
        "decoder (causal ridge scores, fixed per-speed anchor, greedy conditional choices).",
        "",
        f"Cells live in `{summary['study']}` "
        f"(`{summary['experiment_prefixes']['from_scratch']}` and `{summary['experiment_prefixes']['resume']}`); "
        "the frozen register is `registration.json` beside this report.",
        "",
        "Metric: delivered team Sum Rate over 200 decision slots of 0.5 s (100 s) in Mbps. Each JT payload is "
        "counted once (deduplicated). Deterministic execution; no QoS weight.",
        "",
    ]
    for actor, contrast_value in summary["contrasts"].items():
        lines += [f"## {actor}", "",
                  "| Speed (m/s) | 9,600-step Mbps | 19,200-step Mbps | Change [95% CI] | Per-seed change |",
                  "|---:|---:|---:|---:|---:|"]
        for index, speed in enumerate(contrast_value["speeds"]):
            low, high = contrast_value["gain_ci95"][index]
            seeds = contrast_value["per_seed_change_mbps"][str(speed)]
            lines.append(f"|{speed:g}|{contrast_value['reference_mbps'][index]:.2f}|"
                         f"{contrast_value['treatment_mbps'][index]:.2f}|"
                         f"{contrast_value['gain_mbps'][index]:+.2f} [{low:+.2f}, {high:+.2f}]|"
                         + " / ".join(f"{value:+.2f}" for value in seeds) + "|")
        lines.append("")
    lines += [
        "## Checks",
        "",
        f"- Frozen decoder protocol, budget pair and code are locked: `frozen_sha256={summary['frozen_sha256']}`, "
        f"`code_sha256={summary['code_sha256']}`.",
        f"- {pairs} budget pairs: every 9,600-step evaluation and its 19,200-step continuation passed the panel, "
        "budget, experiment-name, run-directory and frozen-setting checks; the resumed configuration differs only "
        "in `experiment_name`, `num_env_steps` and `resume_training_state`.",
        "- Every 19,200-step run restored `models/training_state.pt` from the matching 9,600-step run; the logged "
        "training-curve rows up to 9,600 steps are an exact prefix of the 19,200-step curve.",
        "- Each frozen-decoder record was re-verified against its training evaluation: identical configuration and "
        "evaluation protocol, identical scenario seeds and initial-state digests, 200 decision steps and the mean "
        "of the per-scenario rates.",
        "- No independent confirmation panel, blind-test evaluation or confirmation-selected weight was read.",
        "",
        "## Procedure",
        "",
    ]
    lines += [f"{index}. {step}" for index, step in enumerate(summary["steps"], 1)]
    lines += ["", "## Limitations", ""] + [f"- {item}" for item in summary["limitations"]]
    if summary.get("decoder_source", {}).get("frozen_freeze_matches_protocol") is False:
        lines += ["", "> Warning: the current protocol differs from "
                      "`reports/paper-mobile/sequential-confirmation/freeze.json`; the decoder register was "
                      "frozen from the current sources."]
    lines += [
        "",
        "## Artifacts",
        "",
        "[Per-seed/scenario before and after rates](paired.csv) · [summary](summary.json) · "
        "[frozen registration](registration.json)",
        "",
        "Reproduce from the repository root:",
        "",
        "```powershell",
        "python scripts/compare_sequential_budgets.py freeze",
        "python scripts/compare_sequential_budgets.py run --jobs 1",
        "python scripts/compare_sequential_budgets.py report",
        "```",
        "",
    ]
    return "\n".join(lines)


def report_stage():
    reg = locked()
    contrasts, curves, paired_rows = {}, {}, []
    for actor in ACTORS:
        summary, rows, checks = contrast(reg, actor)
        contrasts[actor] = summary
        curves[actor] = checks
        for row in rows:
            paired_rows.append({"actor": actor, "speed": row["speed"], "train_seed": row["train_seed"],
                                "scenario": row["scenario"], "training_steps_before": BUDGETS["from_scratch"],
                                "training_steps_after": BUDGETS["resume"], "decision_steps": DECISION_STEPS,
                                "objective_seconds": OBJECTIVE_SECONDS, "before_mbps": row["reference"],
                                "after_mbps": row["treatment"], "change_mbps": row["gain"]})
    if registration() != reg:
        raise RuntimeError("Frozen registration changed during reporting")
    summary = {
        "study": reg["study"],
        "report": reg["report"],
        "registration_sha256": digest(REPORT / "registration.json"),
        "frozen_sha256": reg["frozen_sha256"],
        "code_sha256": reg["code_sha256"],
        "decoder_source": reg["decoder_source"],
        "frozen_panel": reg["frozen_panel"],
        "budget": reg["budget"],
        "method": reg["method"],
        "panel": reg["panel"],
        "folders": reg["folders"],
        "experiment_prefixes": reg["experiment_prefixes"],
        "no_independent_test": reg["no_independent_test"],
        "counts": {"cells": len(ACTORS) * len(SPEEDS) * len(SEEDS),
                   "evaluations": 2 * len(ACTORS) * len(SPEEDS) * len(SEEDS),
                   "decoded_panels": 2 * len(ACTORS) * len(SPEEDS) * len(SEEDS),
                   "paired_scenarios": len(paired_rows)},
        "checks": {
            "registration": "freeze compared with confirm_sequential_decoder.protocol() before and after every "
                            "training cell and again before reporting",
            "evaluations": "evaluation phase/seeds/horizon/duration, independent_test=false, experiment name, run "
                           "directory, 9,600/19,200 budget and every frozen common/settings key verified",
            "decoded": "each frozen-decoder record re-verified against its training evaluation (config, evaluation "
                       "protocol, run directory, scenario seeds/digests, decision steps and mean rate)",
            "continuation": "each 19,200-step run restores the exact 9,600-step training state; the complete logged "
                            "curve prefix matches row-for-row; configurations differ only in experiment_name, "
                            "num_env_steps and resume_training_state",
        },
        "training_curves": curves,
        "contrasts": contrasts,
        "steps": reg["procedure"],
        "limitations": reg["limitations"],
    }
    write(REPORT / "summary.json", summary)
    fields = ["actor", "speed", "train_seed", "scenario", "training_steps_before", "training_steps_after",
              "decision_steps", "objective_seconds", "before_mbps", "after_mbps", "change_mbps"]
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "paired.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(paired_rows)
    (REPORT / "report.md").write_text(render_report(summary), encoding="utf8")
    print(json.dumps({actor: value["gain_mbps"] for actor, value in contrasts.items()}), flush=True)
    print(REPORT / "summary.json", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "report"))
    parser.add_argument("--jobs", type=int, default=1, help="concurrent training cells (default: 1)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.stage == "freeze":
        reg = freeze()
        print(STUDY / "freeze.json", flush=True)
        print(REPORT / "registration.json", flush=True)
        print(f"frozen_sha256={reg['frozen_sha256']}", flush=True)
        print(f"code_sha256={reg['code_sha256']}", flush=True)
    elif args.stage == "run":
        run_stage(args.jobs)
    else:
        report_stage()


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    main()
