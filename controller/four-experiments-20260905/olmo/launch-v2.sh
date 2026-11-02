#!/usr/bin/env bash
set -Eeuo pipefail
step=${1:?step}; revision=${2:?immutable HF revision}
case "$step" in 20|40) ;; *) exit 2 ;; esac
readonly root=/home/rebecca/four-experiments-20260905/olmo
readonly prior=/home/rebecca/olmo3-base-tailsft-olmes-20260901
readonly work="$root/step-$step"
readonly python=/home/rebecca/.venvs/posttraining8k-sft/bin/python
mkdir -p "$work/logs" "$work/checkpoints" "$work/outputs"
exec 9>"$work/launch.lock"
flock -n 9 || { echo 'Evaluator already owns the launch lock; retry later' >&2; exit 75; }
test "$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/zone | sed 's|.*/||')" = us-east5-b
test -x "$python"
test -f "$prior/code/workflow/run.py"
test -f "$prior/code/repo/eval/engine.py"
test "$(<"$prior/code/olmes/REVISION")" = 5a51f502d463b8cdc4a2dcad7d7096c41ff1197e
if [[ ! -e "$root/code" ]]; then ln -s "$prior/code" "$root/code"; fi
test "$(readlink -f "$root/code")" = "$prior/code"
if sudo -n fuser /dev/vfio/[0-9]* >/dev/null 2>&1; then
  echo 'BLOCKED: TPU devices occupied; no process stopped' >&2
  exit 3
fi
export PYTHONPATH="$prior/code/repo:$prior/code/olmes:$prior/runtime:$prior/venv/lib/python3.12/site-packages:$prior/code/workflow"
export HF_HOME="$work/hf-runtime" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_ETAG_TIMEOUT=60 HF_HUB_DOWNLOAD_TIMEOUT=120
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
export ENABLE_DISTRIBUTED_INIT=0 JAX_PLATFORMS=tpu TOKENIZERS_PARALLELISM=false
export JAX_COMPILATION_CACHE_DIR="$work/jax-cache" PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
unset JAX_COORDINATOR_ADDRESS JAX_PROCESS_ID JAX_PROCESS_COUNT RAY_ADDRESS
unset TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS TPU_VISIBLE_CHIPS
export EXPECTED_LOCAL_CHIPS=8
export MODEL_STEP="$step" MODEL_REPO="dureduck/Olmo-3-7B-PostTraining8K-SFT-step-$step"
export MODEL_REVISION="$revision" EVAL_WORK="$work"
download_ok=0
for download_attempt in 1 2 3 4 5; do
  if "$python" "$root/prefetch_model.py" --repo "$MODEL_REPO" --revision "$revision" --step "$step" --root "$work"; then
    download_ok=1
    break
  fi
  echo "Checkpoint download attempt $download_attempt failed; retrying cached files after 60s"
  sleep 60
done
test "$download_ok" = 1
"$python" -u "$root/run_checkpoint.py" finalize --seed 0 --shard-index 0 \
  --work "$work" --repo-root "$prior/code/repo" --olmes-dir "$prior/code/olmes" \
  --model-path "$work/olmo3-runtime-model" >>"$work/logs/seed-0-corrected.log" 2>&1
echo "SUCCEEDED step=$step seed=0"
