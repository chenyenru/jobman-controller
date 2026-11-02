#!/bin/bash
set -u

REPO_ROOT="${REPO_ROOT:-/home/rebecca/repo/tpu-vero-eval}"
TPU_NAME="${TPU_NAME:-linrong-v5p-32-2}"
ZONE="${ZONE:-us-central1-a}"
TPU_SSH_USER="${TPU_SSH_USER:-rebecca}"
TPU_SSH_TARGET="${TPU_SSH_USER}@${TPU_NAME}"
NUM_HOSTS="${NUM_HOSTS:-4}"
WORKER_LIST="$(seq -s, 0 $((NUM_HOSTS - 1)))"

VENV="${VENV:-/home/rebecca/.venvs/qwen3vl-grpo-vllm}"
VENV_PYTHON="${VENV_PYTHON:-$VENV/bin/python}"
HF_HOME="${HF_HOME:-/home/rebecca/bucket/hf_cache}"
HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/rebecca/bucket/eval_datasets_cache}"
LMMS_EVAL_HF_TOKENIZER="${LMMS_EVAL_HF_TOKENIZER:-/home/rebecca/bucket/models/Qwen3-VL-8B-Instruct}"

QWEN_INSTRUCT_MODEL="${QWEN_INSTRUCT_MODEL:-/home/rebecca/bucket/models/Qwen3-VL-8B-Instruct}"
QWEN_THINKING_MODEL="${QWEN_THINKING_MODEL:-/home/rebecca/bucket/models/Qwen3-VL-8B-Thinking}"
VERO_8I_MODEL="${VERO_8I_MODEL:-/home/rebecca/bucket/models/Vero-Qwen3I-8B}"
VERO_8T_MODEL="${VERO_8T_MODEL:-/home/rebecca/bucket/models/Vero-Qwen3T-8B}"

COMMON_ENV=(
  "SHARDED=1"
  "VENV=$VENV"
  "VENV_PYTHON=$VENV_PYTHON"
  "HF_HOME=$HF_HOME"
  "HF_HUB_CACHE=$HF_HUB_CACHE"
  "HF_DATASETS_CACHE=$HF_DATASETS_CACHE"
  "LMMS_EVAL_HF_TOKENIZER=$LMMS_EVAL_HF_TOKENIZER"
  "NUM_HOSTS=$NUM_HOSTS"
  "TP=${TP:-4}"
  "CHIPS_PER_PROCESS_BOUNDS=${CHIPS_PER_PROCESS_BOUNDS:-2,2,1}"
)

MODEL_LABELS=(
  "qwen3vl8b_instruct"
  "qwen3vl8b_thinking"
  "vero_8i"
  "vero_8t"
)

MODEL_PATHS=(
  "$QWEN_INSTRUCT_MODEL"
  "$QWEN_THINKING_MODEL"
  "$VERO_8I_MODEL"
  "$VERO_8T_MODEL"
)

TASK_SLUGS=(
  "cv_bench"
  "chartqa"
  "mmmu_pro_vision"
  "vstar_bench"
  "realworldqa"
)

TASKS_QWEN_INSTRUCT=(
  "cv_bench_qwen3_zs_pass@64"
  "chartqa_qwen3vl_zs_pass@64"
  "mmmu_pro_vision_qwen3_zs_pass@64"
  "vstar_bench_qwen3vl_zs_pass@64"
  "realworldqa_qwen3_zs_pass@64"
)

TASKS_QWEN_THINKING=(
  "cv_bench_qwen3_thinking_zs_pass@64"
  "chartqa_qwen3vl_thinking_zs_pass@64"
  "mmmu_pro_vision_qwen3_thinking_zs_pass@64"
  "vstar_bench_qwen3vl_thinking_zs_pass@64"
  "realworldqa_qwen3_thinking_zs_pass@64"
)

TASKS_VERO_8I=(
  "cv_bench_reasoning_pass@64"
  "chartqa_reasoning_pass@64"
  "mmmu_pro_vision_reasoning_pass@64"
  "vstar_bench_reasoning_pass@64"
  "realworldqa_reasoning_pass@64"
)

TASKS_VERO_8T=(
  "cv_bench_reasoning_samplingq3_pass@64"
  "chartqa_reasoning_samplingq3_pass@64"
  "mmmu_pro_vision_reasoning_samplingq3_pass@64"
  "vstar_bench_reasoning_samplingq3_pass@64"
  "realworldqa_reasoning_samplingq3_pass@64"
)

active_tpu_lmms_processes() {
  gcloud alpha compute tpus tpu-vm ssh "$TPU_SSH_TARGET" \
    --zone="$ZONE" \
    --worker="$WORKER_LIST" \
    --batch-size="$NUM_HOSTS" \
    --command='pgrep -af "python -m lmms_eval" || true' 2>/dev/null \
    | grep "/bin/python -m lmms_eval" \
    | grep -v " grep " \
    || true
}

wait_for_tpu_idle() {
  local active
  active="$(active_tpu_lmms_processes)"
  while [[ -n "$active" ]]; do
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] waiting for active TPU lmms_eval processes"
    echo "$active" | sed 's/^/[active] /'
    sleep 60
    active="$(active_tpu_lmms_processes)"
  done
}

task_for_model_index() {
  local model_idx="$1"
  local task_idx="$2"
  case "$model_idx" in
    0) printf '%s\n' "${TASKS_QWEN_INSTRUCT[$task_idx]}" ;;
    1) printf '%s\n' "${TASKS_QWEN_THINKING[$task_idx]}" ;;
    2) printf '%s\n' "${TASKS_VERO_8I[$task_idx]}" ;;
    3) printf '%s\n' "${TASKS_VERO_8T[$task_idx]}" ;;
    *) return 1 ;;
  esac
}

run_one() {
  local model_idx="$1"
  local task_idx="$2"
  local label="${MODEL_LABELS[$model_idx]}"
  local model_path="${MODEL_PATHS[$model_idx]}"
  local task_slug="${TASK_SLUGS[$task_idx]}"
  local task
  local ts
  task="$(task_for_model_index "$model_idx" "$task_idx")"
  ts="$(date -u +%Y%m%dT%H%M%SZ)"

  wait_for_tpu_idle
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] starting ${label} ${task_slug} pass@64 task=${task}"
  env -u IMG_SIZE "${COMMON_ENV[@]}" \
    "TASKS=${task}" \
    "RUN_NAME=${label}_${task_slug}_pass64_${ts}" \
    "MODEL_PATH=${model_path}" \
    bash "$REPO_ROOT/examples/eval_qwen3vl_tpu.sh"
  local status=$?
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] ${label} ${task_slug} pass@64 exit=${status}"
  return "$status"
}

main() {
  cd "$REPO_ROOT" || exit 1

  local overall_status=0
  local model_idx
  local task_idx
  local status

  for model_idx in "${!MODEL_LABELS[@]}"; do
    for task_idx in "${!TASK_SLUGS[@]}"; do
      run_one "$model_idx" "$task_idx"
      status=$?
      if [[ "$status" -ne 0 ]]; then
        overall_status=1
      fi
    done
  done

  if [[ "$overall_status" -ne 0 ]]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] one or more pass@64 runs failed"
  else
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] all pass@64 runs completed successfully"
  fi
  return "$overall_status"
}

main "$@"
