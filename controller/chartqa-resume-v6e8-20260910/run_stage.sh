#!/usr/bin/env bash
set -Eeuo pipefail

readonly stage=${1:?usage: run_stage.sh <1|2> <source-dir> [model-path] [dataset-id]}
readonly source=${2:?qwen3vl-tpu source directory required}
readonly model_path=${3:-Qwen/Qwen3-VL-2B-Instruct}
readonly dataset_id=${4:-HuggingFaceM4/ChartQA}
readonly root=/home/rebecca/chartqa-resume-v6e8
readonly checkpoint_dir="$root/checkpoints"
readonly entry="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly config="$entry/config.yaml"

case "$stage" in
  1)
    readonly max_steps=2
    readonly resume_args=()
    ;;
  2)
    readonly max_steps=4
    readonly resume_args=(
      --set "checkpoint.resume_from=$checkpoint_dir"
      --set checkpoint.resume_step=2
    )
    ;;
  *)
    echo "stage must be 1 or 2" >&2
    exit 64
    ;;
esac

test -f "$config"
mkdir -p "$checkpoint_dir" "$root/samples" "$root/wandb"
exec 9>"$root/training.lock"
flock -n 9 || { echo "another ChartQA training process owns this host" >&2; exit 75; }

export JAX_PLATFORMS=tpu
export TUNIX_JAX_DISTRIBUTED_AUTO_INIT=0
export JAX_PROCESS_ID=0
export HF_HOME="$root/hf-cache"
export HF_DATASETS_CACHE="$root/hf-cache/datasets"
export WANDB_DIR="$root/wandb"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "$source"
python -c 'from pathlib import Path; import subprocess; d=[str(p) for p in Path("/dev/vfio").iterdir() if p.name.isdecimal()]; assert len(d)==8, d; r=subprocess.run(["sudo","-n","fuser",*d],capture_output=True,text=True); assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(), "TPU occupied; no process stopped"'
python -u -m qwen3vl.grpo --config "$config" \
  --set "model.path=$model_path" \
  --set "data.id=$dataset_id" \
  --set "checkpoint.directory=$checkpoint_dir" \
  --set "training.max_steps=$max_steps" \
  "${resume_args[@]}" \
  2>&1 | tee -a "$root/stage-$stage.log"
