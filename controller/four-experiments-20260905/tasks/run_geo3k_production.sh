#!/usr/bin/env bash
# Production entry for the prepared single-host east5 runtime. Not yet enabled.
set -euo pipefail
ROOT=/home/rebecca/four-experiments-20260905/geo3k
test -d "$ROOT/code-production"
exec 9>"$ROOT/production.lock"
flock -n 9 || { echo 'Geo3K runtime busy; retry later' >&2; exit 75; }
export PATH="$ROOT/venv/bin:$PATH" PYTHONPATH="$ROOT/code-production"
export HF_HOME="$ROOT/hf-cache" HF_DATASETS_CACHE="$ROOT/hf-cache/datasets"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS TPU_VISIBLE_CHIPS TPU_PROCESS_ADDRESSES CLOUD_TPU_TASK_ID JAX_COORDINATOR_ADDRESS JAX_PROCESS_COUNT JAX_PROCESS_INDEX
cd "$ROOT/code-production"
# This JSON is intentionally absent. It may only be created after explicit
# user upload approval and a real durable checkpoint-4 upload/restore test.
# Neither a collective test nor local-only restore establishes that evidence.
python - <<'PY'
import json, subprocess, urllib.request
from pathlib import Path
root=Path('/home/rebecca/four-experiments-20260905/geo3k')
authorization=json.loads((root/'production-authorization.json').read_text())
expected={'checkpoint_upload_approved':True,'durable_restore_validated':True,
          'bucket':'rebecca_east5','region':'us-east5','resume_step':4,
          'model_revision':'89644892e4d85e24eaac8bacfd4f463576704203',
          'dataset_revision':'fd21e533e1e50d0662a2bf7b223e60511bd5f8b7'}
assert all(type(authorization.get(k)) is type(v) and authorization[k]==v for k,v in expected.items())
assert authorization['prefix']=='qwen3vl-geo3k-20260905/production-batched'
req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
assert urllib.request.urlopen(req,timeout=10).read().decode().endswith('/us-east5-b')
assert subprocess.check_output(['findmnt','-T',str(root),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
devices=[str(p) for p in Path('/dev/vfio').glob('[0-9]*')]
assert len(devices)==8
owners=subprocess.run(['sudo','-n','fuser',*devices],capture_output=True,text=True)
assert owners.returncode==1 and not owners.stderr.strip(),'Device owner check failed or TPU occupied'
metadata=json.loads((root/'production-batched-checkpoints/4/_CHECKPOINT_METADATA').read_text())
assert metadata['commit_timestamp_nsecs'] and metadata['custom_metadata']['total_updates']==4
assert metadata['custom_metadata']['rollout_step']==1
assert 'GEO3K_FULL_PRODUCTION_BATCH_VALIDATED' in (root/'full-batch-batched-validation.log').read_text()
PY
export CHECKPOINT_BUCKET=rebecca_east5
export CHECKPOINT_PREFIX=qwen3vl-geo3k-20260905/production-batched
exec python "$ROOT/geo3k_entry.py" --config config/grpo/geo3k-2b-train.yaml \
  --set "model.path=$ROOT/model" --set "data.id=$ROOT/dataset" \
  --set rollout.batch_size=8 --set rollout.fsdp=true \
  --set vision.forced_length=8192 --set vision.forced_windows=9 --set vision.forced_hw=8192 \
  --set training.max_steps=248 \
  --set "checkpoint.directory=$ROOT/production-batched-checkpoints" \
  --set "checkpoint.resume_from=$ROOT/production-batched-checkpoints" --set checkpoint.resume_step=4
