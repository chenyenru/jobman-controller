#!/usr/bin/env bash
set -Eeuo pipefail
readonly worker=${1:?worker index}; readonly coordinator=${2:?coordinator address}; readonly deadline=${3:?launch deadline}
readonly root=/home/rebecca/qwen3vl-chartqa-v6e16-west4-20260914
export HOME=/home/rebecca
readonly source_sha=ae7b5208c2c09310565126d51bf90c78801797921ac44b87c89a28b8fc9df63a
readonly source="$root/source-$source_sha"
readonly external_run_id=$(python3 -c "import json; print(json.load(open('$root/claim.json'))['run_id'])")
readonly claim=$(python3 -c "import json; print(json.load(open('$root/claim.json'))['claim_token'])")
test "$worker" -ge 0 && test "$worker" -lt 4; test "$(date +%s)" -lt "$deadline"
test "$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/zone | sed 's|.*/||')" = europe-west4-a
test -s "$root/prepared.json"; test -d "$source"; test "$(findmnt -no SOURCE /home/rebecca/bucket)" = rebecca_europe_west4
exec 9>"$root/training.lock"; flock -n 9 || exit 75
python3 - <<'PY'
from pathlib import Path
import subprocess
p=[str(x) for x in Path('/dev/vfio').iterdir() if x.name.isdecimal()]
assert len(p)==4,p
r=subprocess.run(['sudo','-n','fuser',*p],capture_output=True,text=True)
assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(),(r.returncode,r.stdout,r.stderr)
PY
export PATH="$root/venv/bin:$PATH" PYTHONPATH="$source" HF_HOME="$root/hf-cache" HF_DATASETS_CACHE="$root/hf-cache/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY WANDB_IDENTITY_TOKEN_FILE
export JAX_PLATFORMS=tpu TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1 TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS=300
export JAX_COORDINATOR_ADDRESS="$coordinator:8476" JAX_PROCESS_COUNT=4 JAX_PROCESS_ID="$worker" JAX_ENABLE_COMPILATION_CACHE=false
export QWEN3VL_DEPLOYMENT_TOKEN="$claim" QWEN3VL_SOURCE="$source"
exec "$root/venv/bin/python" -u "$root/tracked_worker.py" "$worker" "$external_run_id"
