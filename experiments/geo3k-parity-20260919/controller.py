
import sys
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
from instance_retry import select as retry_select, permitted as retry_permitted
"""Tracked observation, publication, and bounded same-placement recovery.
No provisioning, no occupant termination, no unchanged deterministic retries.
"""
from control import *
import time,fcntl,hashlib,yaml,sys
from jobman.database import Database
from jobman.external import ExternalRuns
STATE=ROOT/'controller-state.json'
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
from recovery_failures import count_loss,preempted


def persist(s):
    t=STATE.with_suffix('.tmp');t.write_text(json.dumps(s,indent=2));t.replace(STATE)

def observe_workers(claim):
    code=f'''
from pathlib import Path
import json,os,subprocess,time
R=Path({str(ROOT)!r})
worker=int(os.environ['PARITY_WORKER'])
p=R/'status'/f'worker-{{worker}}.json'
if not p.exists():print(json.dumps(dict(missing=True,worker=worker)));raise SystemExit(0)
s=json.loads(p.read_text());s['observed_at']=time.time()
s['same_boot']=s['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
s['child_exists']=bool(s.get('child_pid')) and Path('/proc/'+str(s['child_pid'])).exists()
s['wrapper_exists']=Path('/proc/'+str(s['wrapper_pid'])).exists()
s['identity_matches']=s['attempt_id']=={claim['run_id']!r} and s['experiment_id']=={EXPERIMENT!r}
print(json.dumps(s))
'''
    results=parallel(lambda i:f'PARITY_WORKER={i} python3 -c '+shlex.quote(code),45)
    rows=[]
    for i,r in enumerate(results):
        if r.returncode:rows.append(dict(worker=i,error=r.stderr[-600:]));continue
        try:rows.append(json.loads(r.stdout))
        except ValueError:rows.append(dict(worker=i,error='Invalid worker response'))
    return rows

def tick(s):
    db=Database();store=ExternalRuns(db)
    life=db.experiment_states().get(EXPERIMENT)
    if life is None or life['lifecycle']!='ACTIVE':return False
    claim=json.loads((ROOT/'claim.json').read_text())
    retry_select(s,json.loads((ROOT/'cloud.json').read_text()))
    rows=observe_workers(claim);now=time.time();s['workers']=rows;s['checked_at']=now
    good=[r for r in rows if r.get('identity_matches') and r.get('same_boot') and (now-r.get('heartbeat_at',0)<120 or r.get('state') in {'FAILED','SUCCEEDED'})]
    if len(good)!=8:
        s['phase']='observation-incomplete';s['blocker']='Missing or stale worker evidence; no restart or idleness inferred.';persist(s);return True
    s.pop('blocker',None);s.pop('controller_error',None)
    steps=[r.get('optimizer_step') for r in good]
    measured=min(steps) if all(isinstance(x,int) for x in steps) else None
    progress_time=min(r['progress_observed_at'] for r in good) if measured is not None else None
    old=s.get('optimizer_step')
    if measured is not None and (old is None or measured>old):
        s['failures_without_progress']=0;s['optimizer_step']=measured;s['last_progress_at']=progress_time
        print(json.dumps(dict(event='progress',optimizer_step=measured,at=progress_time)),flush=True)
    phase='training' if measured else good[0]['phase']
    detail=dict(run_id=claim['run_id'],phase=phase,progress={'completed':measured,'total':80},progress_observed_at=progress_time,workers=rows,protocol=str(ROOT/'protocol.json'),wandb=next((dict(url=r['wandb_url']) for r in good if r.get('wandb_url')),None),logs={str(i):str(ROOT/f'logs/worker-{i}.log') for i in range(8)})
    # Keep counter time independent of heartbeat time.
    if any(r.get('child_exists') for r in good):
        store.observe(claim['claim_token'],'RUNNING',detail=json.dumps(detail))
    if measured is not None and (s.get('heartbeat_step')!=measured or s.get('heartbeat_attempt')!=claim['run_id']):
        db.record_workload_heartbeat(EXPERIMENT,job_id=None,phase='training',completed_units=measured,total_units=80,observed_at=progress_time,detail=json.dumps(detail));s['heartbeat_step']=measured;s['heartbeat_attempt']=claim['run_id']
    # Exact receipt read; never list the bucket.
    r=ssh(0,f'cat {ROOT}/shared/latest-durable.json',30)
    if r.returncode==0:
        receipt=json.loads(r.stdout);s['durable_checkpoint']=receipt
        (ROOT/'latest-durable.json').write_text(json.dumps(receipt))
    durable=s.get('durable_checkpoint',{}).get('step',0)
    # Publisher is a separate process: long uploads cannot block worker tracking.
    hf_enabled=json.loads((ROOT/'current-task.json').read_text())['recovery']['hf_publication_enabled']
    s['hf_publication_enabled']=hf_enabled
    pending=[n for n in range(20,durable+1,20) if not (ROOT/f'hf-upload-{n:06d}.json').exists()] if hf_enabled else []
    pid=s.get('publisher_pid')
    alive=False
    if pid:
        try:
            alive=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[0]!='Z'
        except FileNotFoundError:pass
        if not alive:
            try:os.waitpid(pid,os.WNOHANG)
            except ChildProcessError:pass
            if not (ROOT/f"hf-upload-{s['publisher_step']:06d}.json").exists():
                s['publisher_failed_step']=s['publisher_step']
                s['publication_blocker']='HF publication failed; inspect the exact upload log before retrying'
    if pending and not alive:
        n=pending[0]
        if s.get('publisher_failed_step')!=n:
            stream=(ROOT/f'hf-upload-{n:06d}.log').open('a')
            child=subprocess.Popen([sys.executable,str(ROOT/'publish_hf.py'),str(n)],stdout=stream,stderr=subprocess.STDOUT,start_new_session=True);stream.close()
            s['publisher_pid']=child.pid;s['publisher_step']=n
    if s.get('resume_step') is not None and measured is not None and measured>s['resume_step']:
        s['restore_verified']=dict(step=s['resume_step'],subsequent_step=measured,observed_at=progress_time,attempt=claim['run_id'])
    if all(r['state']=='SUCCEEDED' for r in good) and measured==80 and durable==80:
        s['phase']='finalizing'
        if not hf_enabled or (ROOT/'hf-upload-000080.json').exists():
            destination=json.loads((ROOT/'protocol.json').read_text())['recovery']['bucket']
            name=EXPERIMENT+'/evaluation/update-000080.json'
            code="import sys,json,hashlib;sys.path.insert(0,"+repr(str(ROOT))+");from google.cloud import storage;from checkpoint_archive import checked_bucket;b,_=checked_bucket(storage.Client(),"+repr(destination)+");p=b.blob("+repr(name)+").download_as_bytes();e=json.loads(p);assert e['summary']['total']==601 and e['summary']['optimizer_step']==80;print(json.dumps({'sha256':hashlib.sha256(p).hexdigest()}))"
            check=ssh(0,str(ROOT/'venv/bin/python')+' -c '+shlex.quote(code),60);check.check_returncode()
            checksum=json.loads(check.stdout)['sha256']
            store.observe(claim['claim_token'],'SUCCEEDED',detail=json.dumps(detail),output_uri='gs://'+destination+'/'+name,output_checksum=checksum)
            db.set_experiment_lifecycle(EXPERIMENT,'COMPLETED',note='TPU seed0 20-batch comparison complete; final 601-example evaluation and durable GCS resumable checkpoint verified; HF publication follows current task policy. VERL baseline execution remains separate.')
            s['phase']='completed';persist(s)
            try:
                from cleanup_temporary_storage import cleanup
                cleanup()
            except Exception as exc:
                s['temporary_storage_cleanup_error']=str(exc);persist(s)
            print('TPU_COMPARISON_COMPLETE',flush=True);return False
    elif any(r['state']=='FAILED' for r in good):
        if claim['run_id'] not in s.setdefault('counted_failures',[]):
            p=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',TPU,'--project=vision-mix','--zone='+ZONE,'--format=json'],capture_output=True,text=True,timeout=45)
            evidence=json.loads(p.stdout) if p.returncode==0 else {}
            count_loss(s,claim['run_id'],evidence)
            if preempted(evidence):
                store.observe(claim['claim_token'],'ABSENT',detail=json.dumps({'capacity_recovery':{'vm_state':'PREEMPTED','observed_at':time.time()}}))
                s['phase']='pending-capacity';persist(s);return False
        tails=parallel(lambda i:f'tail -35 {ROOT}/logs/worker-{i}.log',30)
        diagnosis='\n'.join(r.stdout[-4000:] for r in tails)
        (ROOT/'failure-diagnosis.log').write_text(diagnosis)
        transient=any(t in diagnosis for t in ['Connection reset by peer','Socket closed','UNAVAILABLE:','preempted'])
        absent=all(not r.get('child_exists') and not r.get('wrapper_exists') for r in good)
        if transient and absent and s['failures_without_progress']<5:
            # Same placement only: cloud/device verification and loss fencing precede recovery.
            cloud();idle();store.observe(claim['claim_token'],'ABSENT',detail='All tracked workers exited; exact devices verified idle after transient transport loss.')
            current=next(r for r in store.rows(EXPERIMENT) if r['run_id']==claim['run_id'])
            if current['state']=='LOST':
                config=yaml.safe_load((ROOT/'config.yaml').read_text())
                if durable:
                    config['checkpoint'].update(resume_from=str(ROOT/'shared/checkpoints'),resume_step=durable)
                    s['resume_step']=durable
                else:s['lost_progress']=measured;config['checkpoint'].update(resume_from=None,resume_step=None)
                # Identical experiment semantics; only full-state resume fields change.
                (ROOT/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
                for i in range(8):
                    subprocess.run(['scp','-q',*ssh_options(i),'-i',KEY,str(ROOT/'config.yaml'),'rebecca@'+hosts()[i]+':'+str(ROOT)+'/config.yaml'],check=True,timeout=45)
                new=store.claim(EXPERIMENT,'seed0-20batches',RESOURCE,expected_tpu_name=TPU)
                (ROOT/'claim.json').write_text(json.dumps(new));(ROOT/'claim.json').chmod(0o600)
                from launch import launch
                launch();s['phase']='recovering';s['optimizer_step']=durable or None
        else:
            s['phase']='pending-recovery';s['blocker']='Runtime failure requires a targeted fix; no unchanged retry. See failure-diagnosis.log.' if s['failures_without_progress']<5 else 'Five failed attempts without measured progress; retries paused.'
    else:s['phase']=phase
    persist(s);return True

sys.path.insert(0,'/home/rebecca/controller');import controller_guard
GUARD=controller_guard.Guard(ROOT,'geo3k-parity-20260919-controller.service',required=['control.py', 'worker.py', 'protocol.json', 'config.yaml', 'launch.py', 'stage.py', 'hf_bridge.py', 'publish_hf.py', 'idle_resume.py'],watch=[ROOT/'controller.py',ROOT/'control.py','/home/rebecca/controller/central-recovery-20260920/instance_retry.py'])
def main():
    with (ROOT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        GUARD.preflight()
        s=json.loads(STATE.read_text()) if STATE.exists() else {'failures_without_progress':0}
        while True:
            try:
                GUARD.tick()
                if not tick(s):break
            except Exception as exc:
                s['controller_error']=str(exc);s['checked_at']=time.time();persist(s)
                print(type(exc).__name__+': '+str(exc),flush=True)
            time.sleep(30)
if __name__=='__main__':main()
