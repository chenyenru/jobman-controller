"""Observe/retain only central2 hardware replicas, never canonical eval progress.

No launches, automatic retries, TPU lifecycle operations, or GCS clients.
Prediction payloads move directly between explicitly verified local disks.
"""
import base64
import fcntl
import hashlib
import inspect
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time

from jobman.database import Database
from jobman.external import ExternalRuns
import inference_worker as worker
from v4_evaluations import TARGETS, ROOT, ZONE, SHARD, resource, experiment

REMOTE = r'''
import base64,hashlib,json,os,re,subprocess,sys,time,urllib.request
from pathlib import Path
request=json.loads(sys.argv[1]);step=request['step'];token=request['token']
assert step in (20,40) and re.fullmatch('[0-9a-f]{32}',token)
req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
assert urllib.request.urlopen(req,timeout=10).read().decode().endswith('/us-central2-b')
root=local(Path('/home/rebecca/four-experiments-20260905/olmo')/f'step-{step}'/'v4-replica-20260905')

def read(path,limit):
    path=local(path)
    assert path.is_relative_to(root) and not path.is_symlink()
    assert path.stat().st_size<=limit,'oversize retained artifact'
    return path.read_bytes()

def final_manifest():
    path=root/'outputs/seed-0/finalize/protocol-manifest.json'
    if not local(path).is_file():return None
    m=json.loads(read(path,1024*1024))
    expected=dict(complete=True,checkpoint_step=step,seed=0,
        model=f'dureduck/Olmo-3-7B-PostTraining8K-SFT-step-{step}',model_revision=REVISIONS[step],
        protocol=f'olmo3-posttraining8k-step{step}-aime2225-tailsft-v1',
        aime_dataset_revision='73e1eba765ad5847cdb5d1e2e7aaf7b22b585798',
        olmes_revision='5a51f502d463b8cdc4a2dcad7d7096c41ff1197e',request_count=3840,sample_count=120,
        run_kind='hardware-replica',accelerator='v4-8',zone='us-central2-b',
        canonical_progress=False,external_claim_token=token)
    assert all(type(m.get(k)) is type(v) and m[k]==v for k,v in expected.items()),'final replica identity mismatch'
    return m

def processes():
    found=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdecimal():continue
        try:
            args=(p/'cmdline').read_bytes().decode().split('\0')
            env=(p/'environ').read_bytes().decode().split('\0')
            stat=(p/'stat').read_text().rsplit(')',1)[1].split()
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        if stat[0]=='Z' or f'JOBMAN_V4_REPLICA_TOKEN={token}' not in env:continue
        if not any(re.fullmatch(re.escape(str(root))+r'/runner-[0-9a-f]{64}\.py',a) for a in args):continue
        found.append(dict(pid=int(p.name),start_ticks=stat[19]))
    return found

def generation_manifest():
    log=root/'evaluation.log'
    if not local(log).is_file():return None,None,[]
    with local(log).open('rb') as f:
        f.seek(0,2);f.seek(max(0,f.tell()-262144));tail=f.read().decode(errors='replace')
    saved=re.findall(r'(?:to|from) (\S+)/predictions-\d{6}\.jsonl',tail)
    if not saved:return None,None,[]
    path=local(saved[-1])
    assert path.parent==local(root/'checkpoints/seed-0'),'checkpoint escaped replica root'
    m=json.loads(read(path/'manifest.json',4*1024*1024))
    generation=checkpoint_manifest(m,step)
    assert generation==path.name,'generation digest mismatch'
    # Exact manifest-indexed names on local disk only; never prefix discovery.
    numbers=[i for i in range(len(m['chunks'])) if (path/f'predictions-{i:06d}.jsonl').is_file()]
    return m,generation,numbers

action=request['action']
if action=='probe':
    p=processes();m,g,n=generation_manifest();final=final_manifest()
    users=device_pids('accel',4)
    result=dict(processes=p,manifest=m,generation=g,available=n,final=final,
                generated_count=sum(len(m['chunks'][i]) for i in n) if m else None,
                device_pids=users,assigned_work_active=process_owns_device(p,users),
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),observed_at=time.time())
elif action=='export':
    generation=request['generation'];numbers=request['numbers']
    assert re.fullmatch('generation-[0-9a-f]{24}',generation) and len(numbers)<=32
    directory=local(root/'checkpoints/seed-0'/generation)
    m=json.loads(read(directory/'manifest.json',4*1024*1024))
    assert checkpoint_manifest(m,step)==generation
    result={};size=0
    for i in numbers:
        assert type(i) is int and 0<=i<len(m['chunks'])
        p=directory/f'predictions-{i:06d}.jsonl'
        if not local(p).is_file():continue
        data=read(p,16*1024*1024);validate_chunk(data,m,i)
        size+=len(data)
        if size>32*1024*1024:break
        result[str(i)]=base64.b64encode(data).decode()
elif action=='final':
    assert final_manifest() is not None
    result={name:base64.b64encode(read(root/'outputs/seed-0/finalize'/name,4*1024*1024)).decode()
            for name in ['protocol-manifest.json','metrics.json','metrics-all.jsonl']}
else:raise RuntimeError('unknown read-only observation request')
print(json.dumps(result,separators=(',',':')))
'''


def remote_source():
    return ('import hashlib,json,re,subprocess\nfrom pathlib import Path\n'
            + 'LOCAL_FS='+repr(worker.LOCAL_FS)+'\nREVISIONS='+repr(worker.REVISIONS)+'\n'
            + '\n'.join(inspect.getsource(f) for f in
                        (worker.local, worker.checkpoint_manifest, worker.validate_chunk,
                         worker.device_pids, worker.process_owns_device)) + REMOTE)


class Observer:
    def __init__(self, db):
        self.db=db
        self.artifacts=worker.local(db.root/'v4-external-artifacts')
        self.artifacts.mkdir(exist_ok=True,mode=0o700)

    def call(self, run, step, action, **extra):
        request=dict(step=step,token=run['claim_token'],action=action,**extra)
        command='python3 -c '+shlex.quote(remote_source())+' '+shlex.quote(json.dumps(request))
        result=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',run['tpu_name'],
            '--project=vision-mix','--zone='+ZONE,'--worker=0','--command='+command],
            capture_output=True,text=True,timeout=90)
        if result.returncode:raise RuntimeError('worker observation failed: '+result.stderr[-1200:])
        return json.loads(result.stdout.strip().splitlines()[-1])

    def cloud(self, run):
        result=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',run['tpu_name'],
            '--project=vision-mix','--zone='+ZONE,'--format=json'],capture_output=True,text=True,timeout=40)
        if result.returncode:raise RuntimeError('cloud observation failed: '+result.stderr[-600:])
        info=json.loads(result.stdout)
        assert info['name'].endswith('/locations/'+ZONE+'/nodes/'+run['tpu_name'])
        assert info['acceleratorType']=='v4-8' and len(info['networkEndpoints'])==1
        self.db.record_resource_observation(run['resource_id'],vm_state=info['state'],
            queued_resource_state='UNKNOWN',observed_at=time.time())
        if info['state']!='READY':raise RuntimeError('TPU state '+info['state'])

    def root(self, run):
        assert re.fullmatch('[0-9a-f]{32}',run['claim_token'])
        return worker.local(self.artifacts/run['experiment_id']/run['claim_token'])

    def retain(self, run, step, observation):
        m,g=observation['manifest'],observation['generation']
        if m is None:return 0
        assert worker.checkpoint_manifest(m,step)==g
        root=self.root(run);cache=root/g
        if shutil.disk_usage(self.artifacts).free<1536*1024**2+4*1024**2:
            raise RuntimeError('controller disk headroom below 1.5 GiB plus manifest allowance')
        worker.immutable(root/'generation',g.encode())
        worker.immutable(cache/'manifest.json',json.dumps(m,sort_keys=True).encode())
        available=observation['available']
        assert len(set(available))==len(available) and all(type(i) is int and 0<=i<len(m['chunks']) for i in available)
        missing=[i for i in available if not (cache/f'predictions-{i:06d}.jsonl').is_file()][:32]
        if missing:
            if shutil.disk_usage(root).free<1536*1024**2+32*1024**2:
                raise RuntimeError('controller disk headroom below 1.5 GiB plus bounded incoming payload')
            fetched=self.call(run,step,'export',generation=g,numbers=missing)
            for key,value in fetched.items():
                i=int(key)
                assert i in missing
                data=base64.b64decode(value,validate=True)
                worker.validate_chunk(data,m,i)
                worker.immutable(cache/f'predictions-{i:06d}.jsonl',data)
                provenance=dict(run_id=run['claim_token'],tpu_name=run['tpu_name'],region='us-central2',
                    run_kind='hardware-replica',canonical_progress=False,sha256=hashlib.sha256(data).hexdigest())
                worker.immutable(cache/f'predictions-{i:06d}.provenance.json',json.dumps(provenance,sort_keys=True).encode())
        count=0
        for i,indices in enumerate(m['chunks']):
            path=cache/f'predictions-{i:06d}.jsonl'
            if path.is_file():
                worker.validate_chunk(path.read_bytes(),m,i)
                count+=len(indices)
        return count

    def finish(self, run, step):
        if shutil.disk_usage(self.artifacts).free<1536*1024**2+12*1024**2:
            raise RuntimeError('controller disk headroom below 1.5 GiB plus final metadata allowance')
        files=self.call(run,step,'final')
        assert set(files)=={'protocol-manifest.json','metrics.json','metrics-all.jsonl'}
        root=self.root(run)/'final'
        for name,value in files.items():
            data=base64.b64decode(value,validate=True)
            if name.endswith('.jsonl'):
                assert [json.loads(line) for line in data.decode().splitlines() if line.strip()]
            else:assert isinstance(json.loads(data),dict) and json.loads(data)
            worker.immutable(root/name,data)
        path=root/'protocol-manifest.json'
        return str(path),hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    db=Database();store=ExternalRuns(db);observer=Observer(db)
    with (observer.artifacts/'observe.lock').open('a') as held:
        try:fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        for tpu,step,_ in TARGETS:
            active=[r for r in store.rows(experiment(step)) if r['shard_id']==SHARD
                    and r['resource_id']==resource(step) and r['tpu_name']==tpu and r['zone']==ZONE
                    and r['state'] in {'LAUNCHING','RUNNING','UNKNOWN'}]
            for run in active:
                try:
                    observer.cloud(run)
                    o=observer.call(run,step,'probe')
                    retained=observer.retain(run,step,o)
                    state='RUNNING' if o['processes'] else 'UNKNOWN'
                    detail=dict(phase='evaluation-process-running' if o['processes'] else 'replica-needs-attention',
                        progress={'completed':o['generated_count'],'total':3840},retained_count=retained,
                        processes=o['processes'],boot_id=o['boot_id'],run_kind='hardware-replica',
                        canonical_progress=False,observation_time=o['observed_at'])
                    final={}
                    if o['final']:
                        detail['phase']='replica-retaining-final-results'
                        if retained==3840:
                            uri,checksum=observer.finish(run,step)
                            state='SUCCEEDED';detail['phase']='replica-completed'
                            final=dict(output_uri=uri,output_checksum=checksum)
                    store.observe(run['claim_token'],state,detail=json.dumps(detail,sort_keys=True),now=o['observed_at'],**final)
                    print(json.dumps(dict(step=step,run_id=run['run_id'],state=state,**detail)),flush=True)
                except Exception as exc:
                    detail=dict(phase='replica-observation-unknown',error=str(exc)[-1600:],
                                run_kind='hardware-replica',canonical_progress=False)
                    store.observe(run['claim_token'],'UNKNOWN',detail=json.dumps(detail,sort_keys=True))
                    print(json.dumps(dict(step=step,state='UNKNOWN',**detail)),flush=True)


if __name__=='__main__':main()
