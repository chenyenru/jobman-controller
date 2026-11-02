#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/home/rebecca/geo3k-parity-20260919
worker=$1
coordinator=$2
attempt=$3
deadline=$4
test "$(date +%s)" -lt "$deadline"
exec 9>"$ROOT/training.lock"
flock -n 9 || exit 75
python3 - <<'PY'
from pathlib import Path
import subprocess
p=[str(x) for x in Path('/dev/vfio').iterdir() if x.name.isdecimal()]
assert len(p)==4
r=subprocess.run(['sudo','-n','fuser',*p],capture_output=True,text=True)
assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(),'TPU occupied'
PY
# Preserve the lock inode; repair only an unheld legacy lock that this user cannot create-open.
python3 - <<'LOCKCHECK'
import os,fcntl,subprocess
p='/tmp/libtpu_lockfile'
try:
    f=os.open(p,os.O_CREAT|os.O_RDWR,0o666)
except PermissionError:
    code="import os,fcntl,subprocess; p='/tmp/libtpu_lockfile'; r=subprocess.run(['fuser',p],capture_output=True); assert r.returncode==1 and not r.stdout and not r.stderr; f=os.open(p,os.O_RDWR); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); os.fchown(f,"+str(os.getuid())+","+str(os.getgid())+"); os.close(f)"
    subprocess.run(['sudo','-n','python3','-c',code],check=True)
    f=os.open(p,os.O_CREAT|os.O_RDWR,0o666)
fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.close(f)
LOCKCHECK
export PATH="$ROOT/venv/bin:$PATH" PYTHONPATH="$ROOT:$ROOT/source" QWEN_PARITY_ROOT="$ROOT" QWEN_PARITY_PROTOCOL="$ROOT/protocol.json"
export HF_HOME="$ROOT/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY
if [[ -f "$ROOT/.auth/wandb" ]]; then export WANDB_API_KEY="$(cat "$ROOT/.auth/wandb")"; fi
export WANDB_DIR="$ROOT/wandb"
mkdir -p "$WANDB_DIR"
export JAX_PLATFORMS=tpu TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1 TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS=600 JAX_COORDINATOR_ADDRESS="$coordinator:8476" JAX_PROCESS_COUNT=8 JAX_PROCESS_ID="$worker" JAX_ENABLE_COMPILATION_CACHE=false
exec "$ROOT/venv/bin/python" -u "$ROOT/worker.py" "$worker" "$attempt"
