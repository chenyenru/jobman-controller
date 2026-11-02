#!/usr/bin/env bash
set -Eeuo pipefail
readonly worker=${1:?physical worker index}
readonly entry=${2:?immutable deployment directory}
readonly server=${3:?private NFS server}
export GEO3K_DEPLOYMENT_TOKEN=${4:?claim token}
readonly step=${5:?durable production step}
readonly deadline=${6:?launch deadline}
readonly rollout_step=${7:?durable rollout counter}
readonly zone=${8:-us-east5-b}
export GEO3K_CHECKPOINT_TRANSPORT=${9:-gcs}
export GEO3K_EXPECTED_ZONE="$zone"
case "$zone:$GEO3K_CHECKPOINT_TRANSPORT" in us-east5-b:gcs|us-east5-b:huggingface|asia-northeast1-b:huggingface) ;; *) exit 76 ;; esac
readonly root=/home/rebecca/four-experiments-20260905/geo3k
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
export GEO3K_HF_TOKEN_FILE="$root/.hf-checkpoint-auth/token"
export JAX_PLATFORMS=tpu TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1
export TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS=300
export GEO3K_TOPOLOGY=v6e-32 GEO3K_XPROF_PORT=9999
export JAX_COORDINATOR_ADDRESS="$server:8476" JAX_PROCESS_COUNT=8 JAX_PROCESS_ID="$worker"
export JAX_ENABLE_COMPILATION_CACHE=false
unset JAX_COMPILATION_CACHE_DIR QWEN3VL_COMPILATION_CACHE_PROCESS_ISOLATED
export GEO3K_SHARED="$root/shared" GEO3K_NFS_SOURCE="$server:$root/shared"
export GEO3K_PHASE=production
export GEO3K_RECOVERY_STEP="$step"
export GEO3K_RECOVERY_ROLLOUT_STEP="$rollout_step"
export CHECKPOINT_PREFIX=${GEO3K_CHECKPOINT_PREFIX:-qwen3vl-geo3k/20260905-east5-v6e32-r2/production}
export WANDB_DIR="$root/wandb"
mkdir -p "$WANDB_DIR"
cd "$source"
python -c 'from pathlib import Path; import subprocess; d=[str(p) for p in Path("/dev/vfio").iterdir() if p.name.isdecimal()]; assert len(d)==4; r=subprocess.run(["sudo","-n","fuser",*d],capture_output=True,text=True); assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(), "TPU occupied; no process stopped"'
test -f "$GEO3K_SHARED/fleet-restored-$GEO3K_DEPLOYMENT_TOKEN.json"
python -u "$entry/multihost_entry.py" --config "$source/config/grpo/geo3k-2b-train.yaml" \
  --set "model.path=$root/model" --set "data.id=$root/dataset" \
  --set 'runtime.mesh_shape=[8,4]' --set checkpoint.max_to_keep=1 \
  --set rollout.fsdp=false --set rollout.batch_size=4 \
  --set rollout.prompts_per_process=64 --set training.prompt_micro_batch_size=128 \
  --set training.max_steps=248 --set checkpoint.every_n_steps=20 \
  --set "checkpoint.directory=$GEO3K_SHARED/fleet-production-$GEO3K_DEPLOYMENT_TOKEN" \
  --set "checkpoint.resume_from=$GEO3K_SHARED/fleet-resume-$GEO3K_DEPLOYMENT_TOKEN" \
  --set "checkpoint.resume_step=$step" \
  --set logging.wandb_enabled=true \
  --set logging.wandb_mode=online \
  --set logging.wandb_project=qwen3vl-2b-geo3k \
  --set logging.wandb_entity=yec01764 \
  --set "logging.wandb_run_name=${GEO3K_WANDB_RUN_NAME:-vanilla-jax-geo3k-15epochs-seed0}" \
  --set "logging.wandb_run_id=${GEO3K_WANDB_RUN_ID:-geo3k-east5-v6e32-15epochs-seed0}" \
  --set logging.wandb_resume=allow \
  --set runtime.run_id=geo3k-east5-v6e32-15epochs-seed0 \
  >>"$root/fleet-production-$GEO3K_DEPLOYMENT_TOKEN.log" 2>&1
touch "$root/fleet-complete-$GEO3K_DEPLOYMENT_TOKEN"
