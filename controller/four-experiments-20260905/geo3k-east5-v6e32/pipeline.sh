#!/usr/bin/env bash
set -Eeuo pipefail
readonly worker=${1:?physical worker index}
readonly entry=${2:?immutable deployment directory}
readonly server=${3:?verified private worker-0 IP}
export GEO3K_DEPLOYMENT_TOKEN=${4:?controller run token}
readonly root=/home/rebecca/four-experiments-20260905/geo3k
exec 9>"$root/east5-training.lock"
flock -n 9 || { echo 'An existing training pipeline owns the lock'; exit 75; }
test "$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/zone | sed 's|.*/||')" = us-east5-b
test -s "$root/east5-source-path"
readonly source=$(<"$root/east5-source-path")
test -x "$root/venv/bin/python"
export PATH="$root/venv/bin:$PATH" PYTHONPATH="$entry:$source"
export HF_HOME="$root/hf-cache" HF_DATASETS_CACHE="$root/hf-cache/datasets"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export JAX_PLATFORMS=tpu TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1
export TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS=300
export JAX_COORDINATOR_ADDRESS="$server:8476" JAX_PROCESS_COUNT=8 JAX_PROCESS_ID="$worker"
export JAX_ENABLE_COMPILATION_CACHE=false
unset JAX_COMPILATION_CACHE_DIR QWEN3VL_COMPILATION_CACHE_PROCESS_ISOLATED
export GEO3K_SHARED="$root/shared" GEO3K_NFS_SOURCE="$server:$root/shared"
export CHECKPOINT_PREFIX=qwen3vl-geo3k/20260905-east5-v6e32-r2
cd "$source"
python -c 'from pathlib import Path; import subprocess; d=[str(p) for p in Path("/dev/vfio").iterdir() if p.name.isdecimal()]; assert len(d)==4; r=subprocess.run(["sudo","-n","fuser",*d],capture_output=True,text=True); assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(), "TPU occupied; no process stopped"'
echo GEO3K_PHASE=storage-preflight
export GEO3K_PHASE=storage-preflight
# The unchanged storage path passed on every host in this deployment. Reuse
# that verified roundtrip when retrying the independent rollout compiler.
test -f "$GEO3K_SHARED/storage-preflight-restored/1/_CHECKPOINT_METADATA"
grep -q '^MULTIHOST_STORAGE_PREFLIGHT_PASSED worker=' "$root/east5-storage-preflight.log"

common=(--config "$source/config/grpo/geo3k-2b-train.yaml"
  --set "model.path=$root/model" --set "data.id=$root/dataset"
  --set 'runtime.mesh_shape=[8,4]' --set checkpoint.max_to_keep=1
  --set rollout.fsdp=false --set rollout.batch_size=4)
export GEO3K_PHASE=training-validation
export CHECKPOINT_PREFIX=qwen3vl-geo3k/20260905-east5-v6e32-r2/validation
echo GEO3K_PHASE="$GEO3K_PHASE"
python -u "$entry/multihost_entry.py" "${common[@]}" \
  --set rollout.prompts_per_process=8 --set training.prompt_micro_batch_size=64 \
  --set training.max_steps=1 --set checkpoint.every_n_steps=1 \
  --set "checkpoint.directory=$GEO3K_SHARED/validation" \
  --set runtime.run_id=geo3k-east5-v6e32-validation \
  >>"$root/east5-training-validation.log" 2>&1

export CHECKPOINT_PREFIX=qwen3vl-geo3k/20260905-east5-v6e32-r2
python -u "$entry/storage_preflight.py" --restore-validation >>"$root/east5-restore-download.log" 2>&1
export GEO3K_PHASE=restore-validation
echo GEO3K_PHASE="$GEO3K_PHASE"
python -u "$entry/multihost_entry.py" "${common[@]}" \
  --set rollout.prompts_per_process=8 --set training.prompt_micro_batch_size=64 \
  --set training.max_steps=1 --set checkpoint.every_n_steps=1 \
  --set "checkpoint.directory=$GEO3K_SHARED/restore-check" \
  --set "checkpoint.resume_from=$GEO3K_SHARED/validation-restored" --set checkpoint.resume_step=1 \
  --set runtime.run_id=geo3k-east5-v6e32-restore-validation \
  >>"$root/east5-restore-validation.log" 2>&1

# The validation used a smaller global batch. Start the scientific run from
# the pinned pretrained model, never from the validation optimizer state.
export GEO3K_PHASE=production
export CHECKPOINT_PREFIX=qwen3vl-geo3k/20260905-east5-v6e32-r2/production
echo GEO3K_PHASE=production
python -u "$entry/multihost_entry.py" "${common[@]}" \
  --set rollout.prompts_per_process=64 --set training.prompt_micro_batch_size=128 \
  --set training.max_steps=248 --set checkpoint.every_n_steps=20 \
  --set "checkpoint.directory=$GEO3K_SHARED/production" \
  --set runtime.run_id=geo3k-east5-v6e32-15epochs-seed0 \
  >>"$root/east5-production.log" 2>&1
echo GEO3K_PRODUCTION_COMPLETE
