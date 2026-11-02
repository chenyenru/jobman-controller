"""Prepare one idle Asia worker from local software and public HF artifacts.

No evaluation launch, TPU lifecycle, or Cloud Storage payload operations.
"""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
TPU = 'rebecca-jobman-suspended-refresh-asia-v6e32-x6-20260905-r1-5'
ZONE = 'asia-northeast1-b'
ROOT = '/home/rebecca/four-experiments-20260905/olmo-asia-65f80875496d'
SHA = '6a91f934dfb8256d81b8ed09578d5621d45d6ea358b61c3f90b30272e22622b9'

def ssh(command):
    return subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',TPU,
        '--project=vision-mix','--zone='+ZONE,'--worker=0','--command='+command],
        capture_output=True,text=True,check=True)

GUARD = r'''
import json, pathlib, socket, subprocess, urllib.request
request=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
assert urllib.request.urlopen(request,timeout=10).read().decode().endswith('/asia-northeast1-b')
assert subprocess.check_output(['findmnt','-T','/home/rebecca','-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
devices=list(pathlib.Path('/dev/vfio').glob('[0-9]*'))
assert len(devices)==4
result=subprocess.run(['sudo','-n','fuser',*map(str,devices)],capture_output=True,text=True)
assert result.returncode==1 and not result.stdout.strip() and not result.stderr.strip(), 'TPU busy or ownership unknown'
print(json.dumps({'host':socket.gethostname(),'idle':True,'local_chips':len(devices)}))
'''

def main():
    cloud=json.loads(subprocess.check_output(['gcloud','compute','tpus','tpu-vm','describe',TPU,
        '--project=vision-mix','--zone='+ZONE,'--format=json'],text=True))
    assert cloud['state']=='READY' and cloud['acceleratorType']=='v6e-32' and len(cloud['networkEndpoints'])==8
    print(ssh('python3 -c '+shlex.quote(GUARD)).stdout,flush=True)
    print(ssh('mkdir -p '+ROOT).stdout,flush=True)
    capsule=Path('/home/rebecca/.local/state/jobman/external-runtime/capsule.tar.gz')
    from inference_runtime import digest
    assert digest(capsule)==SHA
    files=[capsule,HERE/'inference_runtime.py',HERE/'inference_worker.py',HERE/'olmo/prefetch_model.py',HERE/'olmo/run_checkpoint.py']
    subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',*map(str,files),TPU+':'+ROOT+'/',
        '--project=vision-mix','--zone='+ZONE,'--worker=0'],check=True)
    code=GUARD+f'''
import fcntl, sys
sys.path.insert(0,{ROOT!r})
root=pathlib.Path({ROOT!r})
with (root/'preparation.lock').open('a') as held:
    fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from inference_runtime import install
    install(root/'capsule.tar.gz',{SHA!r})
print('ASIA_RUNTIME_INSTALLED',flush=True)
'''
    print(ssh('python3 -c '+shlex.quote(code)).stdout,flush=True)
    command=' '.join(shlex.quote(s) for s in [
        '/home/rebecca/.venvs/posttraining8k-sft/bin/python',ROOT+'/prefetch_model.py',
        '--repo','dureduck/Olmo-3-7B-PostTraining8K-SFT-step-20',
        '--revision','3fe7c5882eb3b978b1b1fae021a1f8a0186e5654','--step','20','--root',ROOT+'/step-20'])
    print(ssh('env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 '+command).stdout,flush=True)
    print('ASIA_OLMO_PREPARED_NO_EVALUATION_LAUNCHED',flush=True)

if __name__=='__main__': main()
