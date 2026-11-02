#!/usr/bin/env bash
set -Eeuo pipefail
readonly worker=${1:?physical worker index}
readonly entry=${2:?immutable deployment directory}
readonly server=${3:?private NFS server}
export GEO3K_DEPLOYMENT_TOKEN=${4:?claim token}
readonly deadline=${5:?launch deadline}
readonly zone=${6:-us-east5-a}
readonly seed=${7:?shuffle seed}
readonly root=/home/rebecca/four-experiments-20260905/geo3k
test "$zone" = us-east5-a
test "$(date +%s)" -lt "$deadline"
test "$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/zone | sed 's|.*/||')" = "$zone"
exec 9>"$root/east5-training.lock"
flock -n 9 || exit 75
readonly source="$root/source-8c49378aa68104a6dcf74cad4f470f8c8607b870f2ef421ac60630ed57e0406d"
test "$(<"$root/east5-source-path")" = "$source"
export PATH="$root/venv/bin:$PATH" PYTHONPATH="$entry:$source"
export HF_HOME="$root/hf-cache" HF_DATASETS_CACHE="$root/hf-cache/datasets"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY
if [[ "$worker" == "${GEO3K_WANDB_WORKER:?verified logging worker required}" ]]; then
  export WANDB_API_KEY="$(<"$root/.wandb-auth/token")"
fi
export JAX_PLATFORMS=tpu TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1
export TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS=300
export JAX_COORDINATOR_ADDRESS="$server:8476" JAX_PROCESS_COUNT=16 JAX_PROCESS_ID="$worker"
export GEO3K_TOPOLOGY=v5p-128
export JAX_ENABLE_COMPILATION_CACHE=false
unset JAX_COMPILATION_CACHE_DIR QWEN3VL_COMPILATION_CACHE_PROCESS_ISOLATED
export GEO3K_SHARED="$root/shared" GEO3K_NFS_SOURCE="$server:$root/shared"
export GEO3K_PHASE=production
export CHECKPOINT_PREFIX=${GEO3K_CHECKPOINT_PREFIX:?fresh checkpoint prefix required}
export WANDB_DIR="$root/wandb"
mkdir -p "$WANDB_DIR"
cd "$source"
python -c 'from pathlib import Path; import subprocess; d=[str(p) for p in Path("/dev/vfio").iterdir() if p.name.isdecimal()]; assert len(d)==4; r=subprocess.run(["sudo","-n","fuser",*d],capture_output=True,text=True); assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(), "TPU occupied; no process stopped"'
python -u "$entry/multihost_entry.py" --config "$source/config/grpo/geo3k-2b-train.yaml" \
  --set "model.path=$root/model" --set "data.id=$root/dataset" --set "data.shuffle_seed=$seed" \
  --set 'runtime.mesh_shape=[16,4]' --set checkpoint.max_to_keep=1 \
  --set rollout.fsdp=false --set rollout.batch_size=4 \
  --set rollout.prompts_per_process=32 --set training.prompt_micro_batch_size=128 \
  --set training.completion_micro_batch_size=2 --set training.max_steps=248 --set checkpoint.every_n_steps=20 \
  --set "checkpoint.directory=$GEO3K_SHARED/fleet-production-$GEO3K_DEPLOYMENT_TOKEN" \
  --set logging.wandb_enabled=true --set logging.wandb_mode=online \
  --set logging.wandb_project=qwen3vl-2b-geo3k --set logging.wandb_entity=yec01764 \
  --set "logging.wandb_run_name=${GEO3K_WANDB_RUN_NAME:?W&B run name required}" \
  --set "logging.wandb_run_id=${GEO3K_WANDB_RUN_ID:?W&B run id required}" \
  --set logging.wandb_resume=allow --set "runtime.run_id=${GEO3K_WANDB_RUN_ID}" \
  >>"$root/fleet-production-$GEO3K_DEPLOYMENT_TOKEN.log" 2>&1
touch "$root/fleet-complete-$GEO3K_DEPLOYMENT_TOKEN"
