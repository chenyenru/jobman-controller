#!/usr/bin/env bash
set -Eeuo pipefail
readonly worker=${1:?worker index}
readonly coordinator=${2:?coordinator address}
readonly claim=${3:?claim token}
readonly deadline=${4:?launch deadline}
readonly root=/home/rebecca/qwen3vl-chartqa-v6e64-20260912
readonly source_sha=4f50abb99dd34b0065b0a3faeb1c24851617ad20c4edbc6c7db7ad66fafef533
readonly source="$root/source-$source_sha"
test "$worker" -ge 0 && test "$worker" -lt 16
test "$(date +%s)" -lt "$deadline"
test "$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/zone | sed 's|.*/||')" = us-east5-b
test -s "$root/prepared.json"
test -d "$source"
test "$(findmnt -no SOURCE /home/rebecca/bucket)" = rebecca_east5
exec 9>"$root/training.lock"
flock -n 9 || exit 75
python3 - <<'PY'
from pathlib import Path
import subprocess
p=[str(x) for x in Path('/dev/vfio').iterdir() if x.name.isdecimal()]
assert len(p)==4,p
r=subprocess.run(['sudo','-n','fuser',*p],capture_output=True,text=True)
assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(),(r.returncode,r.stdout,r.stderr)
PY
export PATH="$root/venv/bin:$PATH" PYTHONPATH="$source"
export HF_HOME="$root/hf-cache" HF_DATASETS_CACHE="$root/hf-cache/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY WANDB_IDENTITY_TOKEN_FILE
export JAX_PLATFORMS=tpu TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1
export TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS=300
export JAX_COORDINATOR_ADDRESS="$coordinator:8476" JAX_PROCESS_COUNT=16 JAX_PROCESS_ID="$worker"
export JAX_ENABLE_COMPILATION_CACHE=false
export QWEN3VL_DEPLOYMENT_TOKEN="$claim"
mkdir -p "$root/logs" "$root/samples"
log="$root/logs/training-$claim-worker-$worker.log"
printf 'CHARTQA_LAUNCH utc=%s host=%s worker=%s claim=%s source_sha=%s\n' "$(date -u +%FT%TZ)" "$(hostname)" "$worker" "$claim" "$source_sha" >"$log"
cd "$source"
"$root/venv/bin/python" -u -m qwen3vl.grpo --config "$root/config.yaml" >>"$log" 2>&1
printf 'CHARTQA_EXIT utc=%s worker=%s rc=0\n' "$(date -u +%FT%TZ)" "$worker" >>"$log"
