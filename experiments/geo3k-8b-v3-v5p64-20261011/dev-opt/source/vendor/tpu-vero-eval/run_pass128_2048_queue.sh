#!/bin/bash
set -u

REPO_ROOT="${REPO_ROOT:-/home/rebecca/repo/tpu-vero-eval}"
ACTIVE_PID="${ACTIVE_PID:-1240051}"
TASKS="${TASKS:-chartqa_qwen3vl_zs_pass@128_2048}"
VENV="${VENV:-/home/rebecca/.venvs/qwen3vl-grpo-vllm}"
VENV_PYTHON="${VENV_PYTHON:-$VENV/bin/python}"
COMMON_ENV=(
  "TASKS=$TASKS"
  "SHARDED=1"
  "VENV=$VENV"
  "VENV_PYTHON=$VENV_PYTHON"
)

wait_for_active_run() {
  if [[ -n "$ACTIVE_PID" ]] && kill -0 "$ACTIVE_PID" 2>/dev/null; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] waiting for active eval pid $ACTIVE_PID"
    while kill -0 "$ACTIVE_PID" 2>/dev/null; do
      sleep 60
    done
  fi
}

run_one() {
  local name_prefix="$1"
  local model_path="$2"
  local ts
  ts="$(date -u +%Y%m%dT%H%M%SZ)"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] starting ${name_prefix}"
  env "${COMMON_ENV[@]}" \
    "MODEL_PATH=$model_path" \
    "RUN_NAME=${name_prefix}_pass128_2048_chartqa_${ts}" \
    bash "$REPO_ROOT/examples/eval_qwen3vl_tpu.sh"
  local status=$?
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] ${name_prefix} exit=${status}"
  return "$status"
}

main() {
  cd "$REPO_ROOT" || exit 1
  wait_for_active_run

  run_one "vero" "/home/rebecca/bucket/models/Vero-Qwen3I-8B"
  local vero_status=$?

  run_one "base_qwen3vl8b" "/home/rebecca/bucket/models/Qwen3-VL-8B-Instruct"
  local base_status=$?

  if [[ "$vero_status" -ne 0 || "$base_status" -ne 0 ]]; then
    exit 1
  fi
}

main "$@"
