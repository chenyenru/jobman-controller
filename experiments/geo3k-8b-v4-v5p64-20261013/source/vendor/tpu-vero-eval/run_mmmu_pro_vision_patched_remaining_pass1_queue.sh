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
HF_HOME="${HF_HOME:-/home/rebecca/.cache/huggingface}"
HF_HUB_CACHE="${HF_HUB_CACHE:-/home/rebecca/.cache/huggingface/hub}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/rebecca/.cache/huggingface/datasets}"
LMMS_EVAL_HF_TOKENIZER="${LMMS_EVAL_HF_TOKENIZER:-/home/rebecca/bucket/models/Qwen3-8B}"

MODEL_LABELS=(
  "qwen3vl8b_instruct"
  "qwen3vl8b_thinking"
  "vero_8t"
)

MODEL_PATHS=(
  "${QWEN_INSTRUCT_MODEL:-/home/rebecca/bucket/models/Qwen3-VL-8B-Instruct}"
  "${QWEN_THINKING_MODEL:-/home/rebecca/bucket/models/Qwen3-VL-8B-Thinking}"
  "${VERO_8T_MODEL:-/home/rebecca/bucket/models/Vero-Qwen3T-8B}"
)

TASK_CONFIGS=(
  "mmmu_pro_vision_qwen3_zs"
  "mmmu_pro_vision_qwen3_thinking_zs"
  "mmmu_pro_vision_reasoning_samplingq3"
)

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
  "MAX_NUM_SEQS=${MAX_NUM_SEQS:-2}"
  "CHIPS_PER_PROCESS_BOUNDS=${CHIPS_PER_PROCESS_BOUNDS:-2,2,1}"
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

run_one() {
  local index="$1"
  local label="${MODEL_LABELS[$index]}"
  local model_path="${MODEL_PATHS[$index]}"
  local task="${TASK_CONFIGS[$index]}"
  local ts
  ts="$(date -u +%Y%m%dT%H%M%SZ)"

  wait_for_tpu_idle
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] starting ${label} mmmu_pro_vision patched pass@1 task=${task}"
  env -u IMG_SIZE "${COMMON_ENV[@]}" \
    "TASKS=${task}" \
    "RUN_NAME=${label}_mmmu_pro_vision_patched_pass1_${ts}" \
    "MODEL_PATH=${model_path}" \
    bash "$REPO_ROOT/examples/eval_qwen3vl_tpu.sh"
  local status=$?
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] ${label} mmmu_pro_vision patched pass@1 exit=${status}"
  return "$status"
}

main() {
  cd "$REPO_ROOT" || exit 1

  local overall_status=0
  local index
  local status

  for index in "${!MODEL_LABELS[@]}"; do
    run_one "$index"
    status=$?
    if [[ "$status" -ne 0 ]]; then
      overall_status=1
    fi
  done

  if [[ "$overall_status" -ne 0 ]]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] one or more patched MMMU-Pro Vision pass@1 reruns failed"
  else
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] all patched MMMU-Pro Vision pass@1 reruns completed successfully"
  fi
  return "$overall_status"
}

main "$@"
