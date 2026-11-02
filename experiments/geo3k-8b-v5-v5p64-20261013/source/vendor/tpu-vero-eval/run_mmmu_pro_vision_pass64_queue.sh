#!/bin/bash
set -u

REPO_ROOT="${REPO_ROOT:-/home/rebecca/repo/tpu-vero-eval}"
TPU_NAME="${TPU_NAME:-linrong-v5p-32-2}"
ZONE="${ZONE:-us-central1-a}"
TPU_SSH_USER="${TPU_SSH_USER:-rebecca}"
TPU_SSH_TARGET="${TPU_SSH_USER}@${TPU_NAME}"
NUM_HOSTS="${NUM_HOSTS:-4}"
WORKER_LIST="$(seq -s, 0 $((NUM_HOSTS - 1)))"

QWEN_INSTRUCT_TASK="${QWEN_INSTRUCT_TASK:-mmmu_pro_vision_qwen3_zs_pass@64}"
QWEN_THINKING_TASK="${QWEN_THINKING_TASK:-mmmu_pro_vision_qwen3_thinking_zs_pass@64}"
VERO_8I_TASK="${VERO_8I_TASK:-mmmu_pro_vision_reasoning_pass@64}"
VERO_8T_TASK="${VERO_8T_TASK:-mmmu_pro_vision_reasoning_samplingq3_pass@64}"
IMG_SIZE="${IMG_SIZE:-512}"
VENV="${VENV:-/home/rebecca/.venvs/qwen3vl-grpo-vllm}"
VENV_PYTHON="${VENV_PYTHON:-$VENV/bin/python}"
HF_HOME="${HF_HOME:-/home/rebecca/.cache/huggingface}"
HF_HUB_CACHE="${HF_HUB_CACHE:-/home/rebecca/.cache/huggingface/hub}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/rebecca/.cache/huggingface/datasets}"
LMMS_EVAL_HF_TOKENIZER="${LMMS_EVAL_HF_TOKENIZER:-/home/rebecca/bucket/models/Qwen3-8B}"

QWEN_INSTRUCT_MODEL="${QWEN_INSTRUCT_MODEL:-/home/rebecca/bucket/models/Qwen3-VL-8B-Instruct}"
QWEN_THINKING_MODEL="${QWEN_THINKING_MODEL:-/home/rebecca/bucket/models/Qwen3-VL-8B-Thinking}"
VERO_8I_MODEL="${VERO_8I_MODEL:-/home/rebecca/bucket/models/Vero-Qwen3I-8B}"
VERO_8T_MODEL="${VERO_8T_MODEL:-zlab-princeton/Vero-Qwen3T-8B}"

COMMON_ENV=(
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
  local task="$3"
  local ts
  ts="$(date -u +%Y%m%dT%H%M%SZ)"

  wait_for_tpu_idle
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] starting ${label} MMMU Pro Vision ${task}"
  env "${COMMON_ENV[@]}" \
    "TASKS=${task}" \
    "RUN_NAME=${label}_mmmu_pro_vision_pass64_${ts}" \
    "MODEL_PATH=${model_path}" \
    bash "$REPO_ROOT/examples/eval_qwen3vl_tpu.sh"
  local status=$?
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] ${label} MMMU Pro Vision ${task} exit=${status}"
  return "$status"
}

main() {
  cd "$REPO_ROOT" || exit 1

  run_one "qwen3vl8b_instruct" "$QWEN_INSTRUCT_MODEL" "$QWEN_INSTRUCT_TASK"
  local qwen_instruct_status=$?

  run_one "vero_8i" "$VERO_8I_MODEL" "$VERO_8I_TASK"
  local vero_8i_status=$?

  run_one "qwen3vl8b_thinking" "$QWEN_THINKING_MODEL" "$QWEN_THINKING_TASK"
  local qwen_thinking_status=$?

  run_one "vero_8t" "$VERO_8T_MODEL" "$VERO_8T_TASK"
  local vero_8t_status=$?

  if [[ "$qwen_instruct_status" -ne 0 || "$vero_8i_status" -ne 0 || "$qwen_thinking_status" -ne 0 || "$vero_8t_status" -ne 0 ]]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] one or more runs failed: qwen_instruct=${qwen_instruct_status} vero_8i=${vero_8i_status} qwen_thinking=${qwen_thinking_status} vero_8t=${vero_8t_status}"
    return 1
  fi
}

main "$@"
