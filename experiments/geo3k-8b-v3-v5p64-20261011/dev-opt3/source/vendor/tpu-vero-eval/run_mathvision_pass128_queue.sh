#!/bin/bash
set -u

REPO_ROOT="${REPO_ROOT:-/home/rebecca/repo/tpu-vero-eval}"
TPU_NAME="${TPU_NAME:-linrong-v5p-32-2}"
ZONE="${ZONE:-us-central1-a}"
TPU_SSH_USER="${TPU_SSH_USER:-rebecca}"
TPU_SSH_TARGET="${TPU_SSH_USER}@${TPU_NAME}"
NUM_HOSTS="${NUM_HOSTS:-4}"
WORKER_LIST="$(seq -s, 0 $((NUM_HOSTS - 1)))"

TASKS="${TASKS:-mathvision_test_qwen3_zs_pass@128}"
IMG_SIZE="${IMG_SIZE:-512}"
VENV="${VENV:-/home/rebecca/.venvs/qwen3vl-grpo-vllm}"
VENV_PYTHON="${VENV_PYTHON:-$VENV/bin/python}"
HF_HOME="${HF_HOME:-/home/rebecca/.cache/huggingface}"
HF_HUB_CACHE="${HF_HUB_CACHE:-/home/rebecca/.cache/huggingface/hub}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/rebecca/.cache/huggingface/datasets}"
LMMS_EVAL_HF_TOKENIZER="${LMMS_EVAL_HF_TOKENIZER:-/home/rebecca/bucket/models/Qwen3-8B}"

COMMON_ENV=(
  "TASKS=$TASKS"
  "IMG_SIZE=$IMG_SIZE"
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
  local label="$1"
  local model_path="$2"
  local ts
  ts="$(date -u +%Y%m%dT%H%M%SZ)"

  wait_for_tpu_idle
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] starting ${label} mathvision pass@128"
  env "${COMMON_ENV[@]}" \
    "RUN_NAME=${label}_mathvision_pass128_${ts}" \
    "MODEL_PATH=${model_path}" \
    bash "$REPO_ROOT/examples/eval_qwen3vl_tpu.sh"
  local status=$?
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] ${label} mathvision pass@128 exit=${status}"
  return "$status"
}

main() {
  cd "$REPO_ROOT" || exit 1

  run_one "base_qwen3vl8b" "/home/rebecca/bucket/models/Qwen3-VL-8B-Instruct"
  local instruct_status=$?

  run_one "qwen3vl8b_thinking" "/home/rebecca/bucket/models/Qwen3-VL-8B-Thinking"
  local thinking_status=$?

  run_one "vero" "/home/rebecca/bucket/models/Vero-Qwen3I-8B"
  local vero_status=$?

  if [[ "$instruct_status" -ne 0 || "$thinking_status" -ne 0 || "$vero_status" -ne 0 ]]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] one or more runs failed: instruct=${instruct_status} thinking=${thinking_status} vero=${vero_status}"
    return 1
  fi
}

main "$@"
