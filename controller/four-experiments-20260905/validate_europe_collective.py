"""Bounded 32-chip communication check; no model/optimizer publication."""
import json
import shlex
import subprocess

TPU='rebecca-jobman-refresh-failed-europe-v6e32-x1-20260905-r1-1'
ROOT='/home/rebecca/four-experiments-20260905/geo3k'
CODE=r'''
import json, os, socket, subprocess, urllib.request
from pathlib import Path
root=Path('/home/rebecca/four-experiments-20260905/geo3k')
assert subprocess.check_output(['findmnt','-T',str(root),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
assert urllib.request.urlopen(req,timeout=10).read().decode().endswith('/europe-west4-a')
artifacts=json.loads((root/'public-artifacts.json').read_text())
assert artifacts['public_artifacts_prepared'] is True
assert artifacts['model_revision']=='89644892e4d85e24eaac8bacfd4f463576704203'
assert artifacts['dataset_revision']=='fd21e533e1e50d0662a2bf7b223e60511bd5f8b7'
devices=[str(p) for p in Path('/dev/vfio').glob('[0-9]*')]
assert len(devices)==4
owners=subprocess.run(['sudo','-n','fuser',*devices],capture_output=True,text=True)
assert owners.returncode==1 and not owners.stderr.strip(), 'Devices busy or owner check failed'
os.environ['JAX_PLATFORMS']='tpu'
import jax
import jax.numpy as jnp
from jax.experimental import multihost_utils
jax.distributed.initialize(initialization_timeout=180)
assert jax.process_count()==8 and jax.local_device_count()==4 and jax.device_count()==32
gathered=multihost_utils.process_allgather(jnp.asarray(jax.process_index(),dtype=jnp.int32),tiled=False)
assert sorted(int(v) for v in jax.device_get(gathered).reshape(-1))==list(range(8))
result=dict(host=socket.gethostname(),process_index=jax.process_index(),process_count=8,
    local_device_count=4,device_count=32,collective_validated=True,grpo_runtime_validated=False)
(root/'collective-validation.json').write_text(json.dumps(result,indent=2))
print('EUROPE_COLLECTIVE='+json.dumps(result),flush=True)
jax.distributed.shutdown()
'''

if __name__=='__main__':
    command=f'flock -n {ROOT}/collective-validation.lock timeout 210 {ROOT}/venv/bin/python -u -c '+shlex.quote(CODE)
    result=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',TPU,
        '--project=vision-mix','--zone=europe-west4-a','--worker=all',
        '--command='+command],capture_output=True,text=True)
    print(result.stdout,flush=True)
    print(result.stderr,flush=True)
    result.check_returncode()
    reports=[json.loads(line.split('=',1)[1]) for line in result.stdout.splitlines() if line.startswith('EUROPE_COLLECTIVE=')]
    assert len(reports)==8 and {r['process_index'] for r in reports}==set(range(8))
    assert len({r['host'] for r in reports})==8
    print('EUROPE_ALL_EIGHT_WORKER_COLLECTIVES_VALIDATED',flush=True)
