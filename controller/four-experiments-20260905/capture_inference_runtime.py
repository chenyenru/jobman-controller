"""One-time capture of the working east5 inference software, not model data."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from jobman.database import Database
import inference_recovery as recovery
import inference_worker as worker
from inference_runtime import digest


def main():
    db=Database(); adapter=recovery.Adapter(db)
    source={'resource_id':recovery.SPECS[20]['initial'],
            'tpu_name':'rebecca-jobman-olmo3-v6e8-retry4-east5b-20260826-3'}
    observation=adapter.probe(source,20)
    if observation.get('state')!='RUNNING' or not observation.get('prepared'):
        raise RuntimeError('runtime source is not a verified running evaluator')
    root=worker.local(db.root/'external-runtime');root.mkdir(exist_ok=True)
    receipt=root/'capsule.json'
    if receipt.exists():
        info=json.loads(receipt.read_text())
        if digest(root/'capsule.tar.gz')!=info['sha256']:
            raise RuntimeError('existing runtime capsule checksum mismatch')
        print(json.dumps(info));return
    files=[recovery.HERE/name for name in ('inference_worker.py','inference_runtime.py')]
    version=hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()[:24]
    remote=worker.ROOT/('runtime-capture-'+version)
    ssh=['gcloud','compute','tpus','tpu-vm','ssh',source['tpu_name'],
         '--project=vision-mix','--zone=us-east5-b','--worker=0']
    subprocess.run(ssh+['--command=mkdir -p '+shlex.quote(str(remote))],check=True)
    subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',*[str(p) for p in files],
                    source['tpu_name']+':'+str(remote)+'/',
                    '--project=vision-mix','--zone=us-east5-b','--worker=0'],check=True)
    output=worker.ROOT/'inference-runtime-capsule.tar.gz'
    code=('import fcntl,json; from pathlib import Path; '
          'from inference_worker import guard; from inference_runtime import capture; '
          'guard("us-east5-b"); '
          f'held=open({str(worker.ROOT/"runtime-capture.lock")!r},"a"); '
          'fcntl.flock(held,fcntl.LOCK_EX); '
          f'print(json.dumps(capture(Path({str(output)!r}))))')
    command='PYTHONPATH='+shlex.quote(str(remote))+' python3 -c '+shlex.quote(code)
    result=subprocess.run(ssh+['--command='+command],capture_output=True,text=True,timeout=900)
    if result.returncode:
        raise RuntimeError('runtime capture failed: '+result.stderr[-4000:])
    info=json.loads(result.stdout.strip().splitlines()[-1])
    subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',source['tpu_name']+':'+str(output),
                    str(root/'capsule.partial.tar.gz'),'--project=vision-mix','--zone=us-east5-b','--worker=0'],
                   check=True,timeout=600)
    partial=root/'capsule.partial.tar.gz'
    if digest(partial)!=info['sha256'] or partial.stat().st_size!=info['bytes']:
        raise RuntimeError('runtime capsule transfer integrity failure')
    partial.replace(root/'capsule.tar.gz')
    info.update(region='us-east5',runtime_fingerprint=observation['runtime_fingerprint'],
                source_tpu=source['tpu_name'])
    worker.immutable(receipt,json.dumps(info,sort_keys=True).encode())
    print(json.dumps(info))


if __name__=='__main__':main()
