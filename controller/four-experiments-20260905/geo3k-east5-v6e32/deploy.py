"""Deploy only to the explicitly requested idle east5 v6e-32; never stop TPUs."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(PARENT))
from prepare_europe_geo3k import SCRIPT as PUBLIC_PREPARE

TPU='rebecca-jobman-refresh-failed-east5b-v6e32-x2-20260905-r1-2'
ZONE='us-east5-b'
ROOT='/home/rebecca/four-experiments-20260905/geo3k'
REPO=Path('/home/rebecca/repo/qwen3vl-tpu')
FLAGS=['--project=vision-mix','--zone='+ZONE]


def ssh(command,worker='all',**kwargs):
    return subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',TPU,*FLAGS,
        '--worker='+str(worker),'--command='+command],check=True,**kwargs)


def main():
    result=subprocess.check_output(['gcloud','compute','tpus','tpu-vm','describe',TPU,*FLAGS,'--format=json'],text=True)
    metadata=json.loads(result)
    if metadata['state']!='READY' or metadata['acceleratorType']!='v6e-32' or len(metadata['networkEndpoints'])!=8:
        raise RuntimeError('requested slice not ready or wrong topology')
    guard=r'''
import json,subprocess,urllib.request
from pathlib import Path
req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
assert urllib.request.urlopen(req,timeout=10).read().decode().endswith('/us-east5-b')
assert subprocess.check_output(['findmnt','-T','/home/rebecca','-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
devices=[str(p) for p in Path('/dev/vfio').iterdir() if p.name.isdecimal()]
assert len(devices)==4
r=subprocess.run(['sudo','-n','fuser',*devices],capture_output=True,text=True)
assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(), 'Devices occupied; no process stopped'
'''
    ssh('python3 -c '+shlex.quote(guard))
    assert subprocess.check_output(['findmnt','-T',str(REPO),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
    paths=[]
    for directory in ('qwen3vl','vendor/tunix','config/grpo'):
        for path in (REPO/directory).rglob('*'):
            if any(p in {'.git','__pycache__','.venv','.pytest_cache'} for p in path.parts):continue
            if path.suffix not in {'.py','.toml','.md','.txt','.yaml','.yml','.json'}:continue
            if path.is_symlink():raise RuntimeError('unreviewed source link')
            if path.is_file():paths.append(path)
    paths += [REPO/name for name in ('pyproject.toml','README.md',
        'tests/geo3k_config_test.py','tests/geo3k_data_test.py','tests/geo3k_reward_test.py','tests/grpo_config_test.py')]
    digest=hashlib.sha256()
    for path in sorted(paths):
        if path.stat().st_size>2*1024**2:raise RuntimeError('unexpected source payload size')
        digest.update(str(path.relative_to(REPO)).encode()+b'\0'+path.read_bytes())
    version=digest.hexdigest()
    archive=HERE/('source-'+version+'.tar.gz')
    if not archive.exists():
        with tarfile.open(archive,'w:gz') as tar:
            for path in sorted(paths):tar.add(path,arcname=str(path.relative_to(REPO)),recursive=False)
    sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    source=ROOT+'/source-'+version
    ssh('mkdir -p '+ROOT)
    subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',str(archive),TPU+':'+ROOT+'/'+archive.name,
                    *FLAGS,'--worker=all'],check=True)
    prepare=PUBLIC_PREPARE.replace('europe-west4-a',ZONE).replace('EUROPE_GEO3K','EAST5_GEO3K')
    prepare += f'''
cd {ROOT}
echo '{sha}  {archive.name}' | sha256sum --check --status
if ! test -d {source}; then
  mkdir {source}.staging
  tar -xzf {archive.name} --no-same-owner --no-same-permissions -C {source}.staging
  mv {source}.staging {source}
fi
{ROOT}/bin/uv pip install --python {ROOT}/venv/bin/python -e {source}/vendor/tunix -e {source} 'jaxlib==0.9.2' 'libtpu==0.0.39' 'kagglesdk<0.1.24' tensorboard importlib_resources google-cloud-storage google-crc32c
cd {source}
JAX_PLATFORMS=cpu PYTHONPATH={source} {ROOT}/venv/bin/python -m pytest tests/geo3k_config_test.py tests/geo3k_data_test.py tests/geo3k_reward_test.py tests/grpo_config_test.py -q
printf '%s' {shlex.quote(source)} >{ROOT}/east5-source-path
echo EAST5_GEO3K_SOURCE_AND_DATA_READY
'''
    bootstrap=HERE/'bootstrap-generated.sh'
    # Generated deployment artifact, not live source. Save a content-addressed
    # copy remotely so a shell never reads a script being edited in place.
    bootstrap_version=hashlib.sha256(prepare.encode()).hexdigest()
    command=f'nohup bash -c {shlex.quote(prepare)} >>{ROOT}/east5-prepare-{bootstrap_version}.log 2>&1 </dev/null & echo PREPARE_PID=$!'
    ssh(command)
    print(json.dumps({'tpu':TPU,'source':source,'prepare_log':f'{ROOT}/east5-prepare-{bootstrap_version}.log',
                      'ips':[e['ipAddress'] for e in metadata['networkEndpoints']], 'workers':8}),flush=True)


if __name__=='__main__':main()
