"""Approved direct source deployment to Europe-local disks, with no GCS relay.

Run only after the named TPU is READY. Public artifacts are prepared separately
by prepare_europe_geo3k.py. This installs code and runs CPU tests, not training.
"""
from pathlib import Path
import hashlib
import shlex
import subprocess
import tarfile

TPU='rebecca-jobman-refresh-failed-europe-v6e32-x1-20260905-r1-1'
ZONE='europe-west4-a'
REMOTE='/home/rebecca/four-experiments-20260905/geo3k'
REPO=Path('/home/rebecca/repo/qwen3vl-tpu')
HERE=Path(__file__).parent
FLAGS=['--project=vision-mix','--zone='+ZONE,'--worker=all']


def main():
    state=subprocess.check_output(['gcloud','compute','tpus','tpu-vm','describe',TPU,
        '--project=vision-mix','--zone='+ZONE,'--format=value(state)'],text=True).strip()
    if state!='READY':
        print(f'DEPLOYMENT_DEFERRED: {TPU} is {state}; no source transferred',flush=True)
        return
    assert subprocess.check_output(['findmnt','-T',str(REPO),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
    ssh=['gcloud','compute','tpus','tpu-vm','ssh',TPU,*FLAGS]
    guard=r'''
import subprocess, urllib.request
from pathlib import Path
req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
assert urllib.request.urlopen(req,timeout=10).read().decode().endswith('/europe-west4-a')
assert subprocess.check_output(['findmnt','-T','/home/rebecca','-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
devices=[str(p) for p in Path('/dev/vfio').glob('[0-9]*')]
assert len(devices)==4
owners=subprocess.run(['sudo','-n','fuser',*devices],capture_output=True,text=True)
assert owners.returncode==1 and not owners.stderr.strip(), 'Worker is busy or device check failed'
'''
    subprocess.run(ssh+['--command=python3 -c '+shlex.quote(guard)],check=True)
    subprocess.run(ssh+['--command=mkdir -p '+REMOTE],check=True)
    paths=[]
    for directory in ('qwen3vl','vendor/tunix'):
        for path in (REPO/directory).rglob('*'):
            if any(p in {'.git','__pycache__','.venv','.pytest_cache'} for p in path.parts): continue
            if path.suffix not in {'.py','.toml','.md','.txt','.yaml','.yml','.json'}: continue
            if path.is_symlink(): raise ValueError(f'Source symlink requires review: {path}')
            if path.is_file(): paths.append(path)
    paths += [REPO/name for name in ('pyproject.toml','README.md',
        'config/grpo/geo3k-2b.yaml','config/grpo/geo3k-2b-train.yaml',
        'scripts/grpo_multihost_preflight.py','tests/geo3k_config_test.py',
        'tests/geo3k_data_test.py','tests/geo3k_reward_test.py','tests/grpo_config_test.py')]
    digest=hashlib.sha256()
    for path in sorted(paths):
        if path.stat().st_size>2*1024**2: raise ValueError(f'Unexpected large source file: {path}')
        digest.update(str(path.relative_to(REPO)).encode()+b'\0'+path.read_bytes())
    sha=digest.hexdigest()
    archive=HERE/f'geo3k-source-{sha}.tar.gz'
    if not archive.exists():
        with tarfile.open(archive,'w:gz') as output:
            for path in sorted(paths): output.add(path,arcname=str(path.relative_to(REPO)),recursive=False)
    archive_sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',str(archive),
        f'{TPU}:{REMOTE}/{archive.name}',*FLAGS],check=True)
    source=f'{REMOTE}/source-{sha}'
    install=f'''set -euo pipefail
cd {REMOTE}
echo '{archive_sha}  {archive.name}' | sha256sum --check --status
if ! test -d {source}; then
  mkdir {source}.staging
  tar -xzf {archive.name} --no-same-owner --no-same-permissions -C {source}.staging
  mv {source}.staging {source}
fi
test -x {REMOTE}/venv/bin/python
{REMOTE}/bin/uv pip install --python {REMOTE}/venv/bin/python -e {source}/vendor/tunix -e {source} 'kagglesdk<0.1.24' tensorboard importlib_resources pytest
cd {source}
JAX_PLATFORMS=cpu PYTHONPATH={source} {REMOTE}/venv/bin/python -m pytest tests/geo3k_config_test.py tests/geo3k_data_test.py tests/geo3k_reward_test.py tests/grpo_config_test.py -q
echo EUROPE_SOURCE_PREPARED={sha}
'''
    subprocess.run(ssh+['--command='+install],check=True)
    print('SOURCE_PREPARED_ON_ALL_WORKERS='+source,flush=True)


if __name__=='__main__': main()
