#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TRAIN_SEED="${1:-1}"
TRAIN_STEPS="${2:-600000}"
PYTHON_BIN="${PYTHON_BIN:-python}"
LOG_DIR="${LOG_DIR:-logs_iicms_physical}"
TAG="${TAG:-rate_physical_iicms_${TRAIN_STEPS}}"

if [[ ! "$TRAIN_SEED" =~ ^[0-9]+$ || ! "$TRAIN_STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "Usage: bash resume_contention_600k.sh [seed] [steps]" >&2
  exit 2
fi

mkdir -p "$LOG_DIR"

latest_completed_run() {
  local candidate run_number highest=0 selected=""
  for candidate in "$1"/run*; do
    run_number="${candidate##*/run}"
    if [[ "$run_number" =~ ^[1-9][0-9]*$ && -f "$candidate/train_completed.json" && -f "$candidate/models/actor.pt" ]] &&
       (( run_number > highest )); then
      highest="$run_number"
      selected="$candidate"
    fi
  done
  printf '%s\n' "$selected"
}

RESULT_ROOT="results/IICMSMobility/PureMobility/mappo"
MLP_RUN="$(latest_completed_run "$RESULT_ROOT/${TAG}_mlp_s${TRAIN_SEED}")"
TF_RUN="$(latest_completed_run "$RESULT_ROOT/${TAG}_tf_actor_s${TRAIN_SEED}")"

resume_evaluation() {
  local run=$1 execution result_dir baseline_dir resume_log
  local execution_args
  resume_log="$LOG_DIR/seed${TRAIN_SEED}_resume.log"
  if [[ ! -f "$run/checkpoint_selection.json" ]]; then
    "$PYTHON_BIN" select_best_checkpoint.py --run_dir "$run" --metric system_se --qos_penalty_weight 0 \
      2>&1 | tee -a "$resume_log"
  fi
  for execution in deterministic stochastic; do
    result_dir="$run/evaluation_$execution"
    if [[ ! -f "$result_dir/${run##*/}.json" ]]; then
      execution_args=()
      if [[ "$execution" == "stochastic" ]]; then execution_args+=(--stochastic); fi
      "$PYTHON_BIN" evaluate_iicms.py --run_dir "$run" --out "$result_dir" "${execution_args[@]}" \
        2>&1 | tee -a "$resume_log"
    fi
  done
  baseline_dir="$run/baseline_fixed_cb_l5_deterministic"
  if [[ ! -f "$baseline_dir/${run##*/}.json" ]]; then
    "$PYTHON_BIN" evaluate_iicms.py --run_dir "$run" --out "$baseline_dir" \
      --fixed_action CB_L5 --policy_label fixed_cb_l5 2>&1 | tee -a "$resume_log"
  fi
}

if [[ -z "$MLP_RUN" ]]; then
  echo "Completed MLP run not found for ${TAG}, seed ${TRAIN_SEED}." >&2
  echo "Run the normal MLP+TF script instead." >&2
  exit 1
fi
resume_evaluation "$MLP_RUN"

if [[ -n "$TF_RUN" ]]; then
  resume_evaluation "$TF_RUN"
else
  echo "===== resume: train and evaluate Controlled TF ====="
  CONTENTION_ALGOS=tf \
  TAG="$TAG" LOG_DIR="$LOG_DIR" \
  bash run_contention_600k.sh "$TRAIN_SEED" "$TRAIN_STEPS" \
    2>&1 | tee -a "$LOG_DIR/seed${TRAIN_SEED}_resume.log"
fi
