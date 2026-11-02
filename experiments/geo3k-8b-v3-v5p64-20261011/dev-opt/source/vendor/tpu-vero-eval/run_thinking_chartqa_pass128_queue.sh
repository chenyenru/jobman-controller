#!/bin/bash
set -u

REPO_ROOT="${REPO_ROOT:-/home/rebecca/repo/tpu-vero-eval}"
ACTIVE_PID="${ACTIVE_PID:-1396184}"
ACTIVE_RUN_GREP="${ACTIVE_RUN_GREP:-base_qwen3vl8b_stem_pass128_20260601T171350Z}"
TPU_NAME="${TPU_NAME:-linrong-v5p-32-2}"
ZONE="${ZONE:-us-central1-a}"
TPU_SSH_USER="${TPU_SSH_USER:-rebecca}"
TPU_SSH_TARGET="${TPU_SSH_USER}@${TPU_NAME}"
NUM_HOSTS="${NUM_HOSTS:-4}"
WORKER_LIST="$(seq -s, 0 $((NUM_HOSTS - 1)))"
TASKS="${TASKS:-chartqa_qwen3vl_zs_pass@128}"
VENV="${VENV:-/home/rebecca/.venvs/qwen3vl-grpo-vllm}"
VENV_PYTHON="${VENV_PYTHON:-$VENV/bin/python}"
MODEL_PATH="${MODEL_PATH:-/home/rebecca/bucket/models/Qwen3-VL-8B-Thinking}"

COMMON_ENV=(
  "TASKS=$TASKS"
  "SHARDED=1"
  "VENV=$VENV"
  "VENV_PYTHON=$VENV_PYTHON"
  "MODEL_PATH=$MODEL_PATH"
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
    | grep -v "Qwen3-VL-8B-Thinking" \
    || true
}

wait_for_active_run() {
  local active

  active="$(active_tpu_lmms_processes)"
  if [[ -n "$active" ]]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] waiting for active TPU lmms_eval processes"
    while [[ -n "$active" ]]; do
      echo "$active" | sed 's/^/[active] /'
      sleep 60
      active="$(active_tpu_lmms_processes)"
    done
    return
  fi

  if [[ -n "$ACTIVE_PID" ]] && kill -0 "$ACTIVE_PID" 2>/dev/null; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] waiting for active eval pid $ACTIVE_PID"
    while kill -0 "$ACTIVE_PID" 2>/dev/null; do
      sleep 60
    done
    return
  fi

  if [[ -n "$ACTIVE_RUN_GREP" ]] && pgrep -af "$ACTIVE_RUN_GREP" >/dev/null 2>&1; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] waiting for active run matching '$ACTIVE_RUN_GREP'"
    while pgrep -af "$ACTIVE_RUN_GREP" >/dev/null 2>&1; do
      sleep 60
    done
  fi
}

main() {
  cd "$REPO_ROOT" || exit 1
  wait_for_active_run

  local ts
  ts="$(date -u +%Y%m%dT%H%M%SZ)"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] starting qwen3vl8b_thinking chartqa pass@128"
  env "${COMMON_ENV[@]}" \
    "RUN_NAME=qwen3vl8b_thinking_pass128_chartqa_${ts}" \
    bash "$REPO_ROOT/examples/eval_qwen3vl_tpu.sh"
  local status=$?
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] qwen3vl8b_thinking chartqa pass@128 exit=${status}"
  return "$status"
}

main "$@"
