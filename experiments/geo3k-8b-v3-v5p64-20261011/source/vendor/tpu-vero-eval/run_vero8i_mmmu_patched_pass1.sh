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
MODEL_PATH="${MODEL_PATH:-/home/rebecca/bucket/models/Vero-Qwen3I-8B}"
UPSTREAM_TMUX_SESSION="${UPSTREAM_TMUX_SESSION:-vero8i_remaining_pass1}"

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

wait_for_upstream_queue() {
  while tmux has-session -t "$UPSTREAM_TMUX_SESSION" 2>/dev/null; do
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] waiting for tmux session ${UPSTREAM_TMUX_SESSION} to finish"
    sleep 60
  done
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

main() {
  cd "$REPO_ROOT" || exit 1

  wait_for_upstream_queue
  wait_for_tpu_idle

  local ts
  ts="$(date -u +%Y%m%dT%H%M%SZ)"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] starting patched Vero-8I MMMU-Pro Vision pass@1"
  env -u IMG_SIZE \
    SHARDED=1 \
    VENV="$VENV" \
    VENV_PYTHON="$VENV_PYTHON" \
    HF_HOME="$HF_HOME" \
    HF_HUB_CACHE="$HF_HUB_CACHE" \
    HF_DATASETS_CACHE="$HF_DATASETS_CACHE" \
    LMMS_EVAL_HF_TOKENIZER="$LMMS_EVAL_HF_TOKENIZER" \
    NUM_HOSTS="$NUM_HOSTS" \
    TP="${TP:-4}" \
    MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}" \
    CHIPS_PER_PROCESS_BOUNDS="${CHIPS_PER_PROCESS_BOUNDS:-2,2,1}" \
    TASKS="mmmu_pro_vision_reasoning" \
    RUN_NAME="vero_8i_mmmu_pro_vision_patched_pass1_${ts}" \
    MODEL_PATH="$MODEL_PATH" \
    bash "$REPO_ROOT/examples/eval_qwen3vl_tpu.sh"
  local status=$?
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] patched Vero-8I MMMU-Pro Vision pass@1 exit=${status}"
  return "$status"
}

main "$@"
