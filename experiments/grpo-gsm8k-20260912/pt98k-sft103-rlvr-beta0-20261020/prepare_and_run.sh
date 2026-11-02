#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
root=/home/rebecca/grpo-gsm8k-20260912
adapter=$root/pt98k-sft103-rlvr-beta0-20261020
runtime=/home/rebecca/grpo-gsm8k-runtime
source_dir=$root/maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28
export UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu VLLM_TARGET_DEVICE=tpu
export GEMMA_GRPO_MEMORY_FIXES=1 GEMMA_GRPO_HOST_OPTIMIZER=0
mkdir -p "$runtime" "$source_dir"
if ! test -f "$runtime/v6e16-runtime-ready.json"; then
 echo GRPO_PHASE=STAGING_RUNTIME
 tar -xzf "$adapter/source.tar.gz" -C "$source_dir"
 if ! test -x /home/rebecca/.local/bin/uv; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/home/rebecca/.local/bin sh
 fi
 uv=/home/rebecca/.local/bin/uv
 # A reused host may carry an older uv that cannot resolve the pinned interpreter: refresh it first.
 if ! "$uv" python find 3.12.14 >/dev/null 2>&1 && ! "$uv" python install 3.12.14 >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/home/rebecca/.local/bin sh
  "$uv" python install 3.12.14
 fi
 if ! test -x "$runtime/venv/bin/python"; then "$uv" venv --python 3.12.14 "$runtime/venv"; fi
 py=$runtime/venv/bin/python
 if ! test -f "$runtime/v6e16-base-installed"; then
  "$uv" pip install --python "$py" -e "$source_dir[tpu-post-train]" --resolution=lowest
  touch "$runtime/v6e16-base-installed"
 fi
 if ! test -f "$runtime/v6e16-extra-installed"; then
  "$uv" pip install --python "$py" 'google-tunix @ https://github.com/google/tunix/archive/c4ec573d29e4c3a3955b348256d464b119c8a6d1.zip' --no-deps
  "$uv" pip install --python "$py" 'vllm @ git+https://github.com/vllm-project/vllm@0ba2aa35a81dcc3246b26291368b53fa2389c7d7' --no-deps --no-build-isolation
  "$uv" pip install --python "$py" "$adapter/tpu_inference-0.0.0.post2.tar.gz" "$source_dir/src/maxtext/integration/vllm" --no-deps --no-build-isolation
  "$uv" pip install --python "$py" 'wandb==0.28.0'
  touch "$runtime/v6e16-extra-installed"
 fi
 "$py" "$root/runtime_patch.py" --source-root "$source_dir" --venv "$runtime/venv"
 JAX_PLATFORMS=cpu "$py" - <<'PY'
import pathlib,json,hashlib,importlib.metadata as m
import tpu_inference,tunix,vllm
from maxtext.layers import moe
from tpu_inference.layers.common import fused_moe_gmm
assert hashlib.sha256(pathlib.Path(moe.__file__).read_bytes()).hexdigest()=='6f8c38e0d4b43c2c0730481a1a5ed71f441c55c15c9746ec87a527802a5de28a'
assert hashlib.sha256(pathlib.Path(fused_moe_gmm.__file__).read_bytes()).hexdigest()=='98d5cb0f385f5a3a633ec2617642469e888f8d9858f4740e4c1868a876a18ecf'
assert m.version('jax')=='0.11.0' and m.version('flax')=='0.12.8'
p=pathlib.Path('/home/rebecca/grpo-gsm8k-runtime/v6e16-runtime-ready.json');p.write_text(json.dumps({n:m.version(n) for n in ['jax','flax','google-tunix','vllm','tpu-inference']}))
PY
fi
# The run's recipe files (pt98k config, data template) go into the shared source tree even on a host whose runtime
# another Gemma GRPO run built; the GSM8K recipe files it rewrites are byte-identical.
"$runtime/venv/bin/python" "$adapter/materialize.py"
# Regional compile cache (2026-10-22 cold-start cut, compile_cache.py): the controller chose ONE artifact for every
# worker of this attempt (generation, size and sha256 pinned). Restore it before the ready barrier; a failure exits 86
# here, so no worker enters JAX collectives and all hosts start with identical caches.
# Every attempt also prunes other attempts' per-attempt cache directories on this host.
JAX_PLATFORMS=cpu "$runtime/venv/bin/python" "$adapter/compile_cache.py" prepare
# Wait for every host's real runtime setup to finish before entering JAX collectives.
python3 - <<'PYREADY'
import pathlib,json,os,time
r=pathlib.Path('/home/rebecca/grpo-gsm8k-20260912/pt98k-sft103-rlvr-beta0-20261020');p=r/(os.environ['JOB_ID']+'.worker-'+os.environ['GRPO_WORKER']+'.ready.json');tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(run_id=os.environ['GRPO_RUN_ID'],worker=int(os.environ['GRPO_WORKER']),ready_at=time.time())));tmp.replace(p)
start=r/('start-'+os.environ['GRPO_RUN_ID']+'.json')
while not start.exists():time.sleep(2)
assert json.loads(start.read_text())['run_id']==os.environ['GRPO_RUN_ID']
PYREADY
# All four tracked workers now enter the same production command. JAX waits for peers.
JAX_PLATFORMS=cpu "$runtime/venv/bin/python" - <<'PYREGION'
import urllib.request,json,pathlib,os
from google.cloud import storage
zone=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})).read().decode().split('/')[-1]
region=zone.rsplit('-',1)[0];bucket={'europe-west4':'rebecca_europe_west4','us-east5':'rebecca_east5','us-central1':'rebecca_central1'}[region];b=storage.Client().bucket(bucket);b.reload();assert b.location.upper()==region.upper();p=json.loads(pathlib.Path('/home/rebecca/grpo-gsm8k-20260912/pt98k-sft103-rlvr-beta0-20261020/plan.json').read_text());assert p['env']['TPU_ZONE']==zone
for arg in p['command']:
 if '=gs://' in arg:assert arg.split('=gs://',1)[1].split('/')[0]==bucket,'Foreign-region GCS path rejected'
# Same-region start checkpoint must be committed (direct metadata read; never a listing).
meta=p['init_checkpoint']['commit_metadata'];name=meta.split('gs://'+bucket+'/',1)[1]   # SFT: <ckpt>/_CHECKPOINT_METADATA; base: 0/_CHECKPOINT_METADATA
assert json.loads(b.blob(name).download_as_bytes()).get('commit_timestamp_nsecs'),'start checkpoint not committed: '+meta
PYREGION
# A host reused after another user's job keeps their /tmp/libtpu_lockfile; libtpu then refuses to
# start even with no process on the chips. Clear it only when every local device is verifiably idle.
if test -e /tmp/libtpu_lockfile && ! sudo -n fuser /dev/vfio/[0-9]* >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile && echo GRPO_STALE_TPU_LOCK_REMOVED; fi
export TPU_LOG_DIR=/home/rebecca/grpo-gsm8k-runtime/tpu_logs; mkdir -p "$TPU_LOG_DIR"
echo GRPO_PHASE=STARTING_PRODUCTION
cd "$source_dir"
exec "$runtime/venv/bin/python" "$adapter/exec_plan.py"
