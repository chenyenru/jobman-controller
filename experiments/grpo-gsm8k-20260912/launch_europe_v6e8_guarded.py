"""Exact authorized Europe v6e-8 smoke; resumable setup, single-use dispatch."""
import fcntl, hashlib, json, netrc, os, shlex, subprocess, tempfile, time
from pathlib import Path
import yaml
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from launch_qwen_pair import atomic_text

ROOT=Path('/home/rebecca/grpo-gsm8k-20260912')
TPU='rebecca-europe-west4-a-v6e8-machine-2-r-r04bc0fce69f065d52562'
ZONE='europe-west4-a';RESOURCE='europe-west4-a-v6e8-extra2-20260913:1'
QUEUE=RESOURCE.rsplit(':',1)[0];EXPERIMENT='gemma4-base-grpo-v6e8-memory-diagnostic-20260915'
JOB='gemma4-base-grpo-v6e8-host-optimizer-west4-20260916-r1'
CONFIG='rl_gsm8k_gemma4_26b_a4b_base_start.yml'
CHECKPOINT='gs://rebecca_europe_west4/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-west4-v1/0/items'
OUTPUT='gs://rebecca_europe_west4/afterpretraining/grpo-gsm8k/smoke/'+JOB
RECEIPT=ROOT/(JOB+'-launch.json');STATUS=ROOT/(JOB+'-controller.json')
ACTIVE={'LAUNCHING','RUNNING','UNKNOWN'}
NAMES=('maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28.tar.gz','tpu_inference-0.0.0.post2.tar.gz',
'external_entry.sh','run_nonpathways.sh','runtime_patch.py','tracked_entry.py','memory_diagnostic.py','host_offload.py',
'gemma_v6e8_train_entry.py','gemma_v6e32_train_entry.py','gemma_kernel_contract.py','gemma_direct_sync_guard.py',
'gemma_safe_transfer.py','gemma_generation_cache.py','gemma_update_capture.py','gemma_staged_smoke.py','memory_kind_transfer.py','gemma_rollout_ownership.py','gemma_smoke_parity.py')

def write(path,data):atomic_text(path,json.dumps(data,indent=2)+'\n')
def status(phase,**kw):
    write(STATUS,dict(phase=phase,checked_at=time.time(),tpu=TPU,job_id=JOB,**kw));print(phase,flush=True)
def command(args,timeout=180):
    return subprocess.run(args,check=True,text=True,capture_output=True,timeout=timeout).stdout

def ssh(code,timeout=180):
    return command(['gcloud','compute','tpus','tpu-vm','ssh',TPU,'--project=vision-mix','--zone='+ZONE,'--worker=0',
                    '--ssh-flag=-oBatchMode=yes','--ssh-flag=-oStrictHostKeyChecking=yes','--ssh-flag=-oConnectTimeout=30',
                    '--command='+code],timeout)

def detail(phase):
    return json.dumps(dict(phase=phase,framework='maxtext-tunix-nonpathways',tracking=dict(schema_version=1,
        root=str(ROOT),job_id=JOB,config_name=CONFIG,total_steps=1,wandb_project='gsm8k-grpo-maxtext-tunix',wandb_run_name=JOB)))

def verify():
    d=json.loads(command(['gcloud','compute','tpus','tpu-vm','describe',TPU,'--project=vision-mix','--zone='+ZONE,
                          '--format=json(name,state,health,acceleratorType,networkEndpoints,createTime)']))
    if d['state']!='READY' or d.get('health')!='HEALTHY' or d['acceleratorType']!='v6e-8' or len(d['networkEndpoints'])!=1:
        raise RuntimeError('Exact TPU readiness/topology failed')
    out=ssh("bash -lc "+shlex.quote('set -eu; for i in {0..7}; do test -e /dev/vfio/$i; if sudo -n fuser /dev/vfio/$i >/dev/null 2>&1; then exit 75; else test $? = 1; fi; done; cat /proc/sys/kernel/random/boot_id; echo ALL_EIGHT_DEVICES_IDLE'))
    if 'ALL_EIGHT_DEVICES_IDLE' not in out:raise RuntimeError('No device idle proof')
    return dict(observed_at=time.time(),cloud=d,worker_evidence=out)

def current(store,receipt=None):
    rows=store.rows()
    matching=[r for r in rows if r['state'] in ACTIVE and (r['resource_id']==RESOURCE or r['experiment_id']==EXPERIMENT)]
    if receipt:
        if len(matching)!=1 or matching[0]['run_id']!=receipt['run_id']:raise RuntimeError('Exclusive claim changed')
        saved=matching[0]
        if saved['tpu_name']!=TPU:raise RuntimeError('Claimed TPU changed')
        with store.db.connect() as c:
            row=c.execute('SELECT current_claim_token FROM experiment_shards WHERE experiment_id=? AND shard_id=?',(EXPERIMENT,'gsm8k-grpo')).fetchone()
        if row is None or row['current_claim_token']!=saved['claim_token']:raise RuntimeError('Claim fenced')
        return saved
    if matching:raise RuntimeError('Target or logical experiment already owned')

def claim(db,store,evidence):
    with request_lock(db.root):
        identity=db.resource_observation_identity(RESOURCE)
        if identity['tpu_name']!=TPU or identity['accelerator']!='v6e-8' or identity['zone']!=ZONE:raise RuntimeError('Registry identity changed')
        current(store)
        if time.time()-evidence['observed_at']>120:raise RuntimeError('Idle evidence expired')
        registry=default_registry_path(db);data=yaml.safe_load(registry.read_text())
        write(ROOT/(JOB+'-registry-before.json'),data)
        experiment=next(e for e in data['experiments'] if e['id']==EXPERIMENT)
        # Old inference is already LOST and PAUSED. Keep it pending, only remove routing.
        for e in data['experiments']:
            if e['id']!=EXPERIMENT and RESOURCE in e.get('assigned_resource_ids',[]):
                e['assigned_resource_ids'].remove(RESOURCE)
        experiment['assigned_resource_ids']=[RESOURCE]
        experiment['allowed_regions']=sorted(set(experiment.get('allowed_regions',[]))|{'europe-west4'})
        experiment.setdefault('artifact_buckets',{})['europe-west4']=['rebecca_europe_west4']
        BoardRegistry.model_validate(data);atomic_text(registry,yaml.safe_dump(data,sort_keys=False))
        db.register_experiment_shards(EXPERIMENT,['gsm8k-grpo'])
        saved=store.claim(EXPERIMENT,'gsm8k-grpo',RESOURCE,expected_tpu_name=TPU)
        store.observe(saved['claim_token'],'UNKNOWN',detail=detail('staging'))
        receipt=dict(run_id=saved['run_id'],job_id=JOB,tpu=TPU,resource=RESOURCE,phase='CLAIMED',identity=identity,idle_evidence=evidence,created_at=time.time())
        write(RECEIPT,receipt);return receipt

def stage(store,receipt):
    current(store,receipt)
    assets=Path('/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets')
    files=[ROOT/n for n in NAMES]
    model=[assets/n for n in ('config.json','generation_config.json','model.safetensors.index.json','processor_config.json','tokenizer.json','tokenizer_config.json')]
    ssh('mkdir -p '+shlex.quote(str(ROOT))+' '+shlex.quote(str(assets)))
    common=['--project=vision-mix','--zone='+ZONE,'--worker=0','--scp-flag=-oBatchMode=yes','--scp-flag=-oStrictHostKeyChecking=yes']
    command(['gcloud','compute','tpus','tpu-vm','scp',*map(str,files),TPU+':'+str(ROOT)+'/',*common],1200)
    auth=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai')
    if not auth or not auth[2]:raise RuntimeError('No authenticated W&B credential available')
    # Stage only the approved W&B entry, never unrelated .netrc credentials.
    with tempfile.TemporaryDirectory(prefix='gemma-wandb-') as temporary:
        credential=Path(temporary)/'.wandb-netrc'
        credential.write_text('machine api.wandb.ai login '+shlex.quote(auth[0] or 'user')+' password '+shlex.quote(auth[2])+'\n')
        credential.chmod(0o600)
        command(['gcloud','compute','tpus','tpu-vm','scp',str(credential),TPU+':'+str(ROOT)+'/',*common],300)
    command(['gcloud','compute','tpus','tpu-vm','scp',*map(str,model),TPU+':'+str(assets)+'/',*common],600)
    checks=['set -eu']
    for p in files+model:
        checks.append('test "$(sha256sum '+shlex.quote(str(p))+" | cut -d' ' -f1)\" = "+hashlib.sha256(p.read_bytes()).hexdigest())
    checks.extend(['install -m 600 '+str(ROOT/'.wandb-netrc')+' /home/rebecca/.netrc', 'rm -f '+str(ROOT/'.wandb-netrc'),
        'chmod 700 '+str(ROOT/'external_entry.sh')+' '+str(ROOT/'run_nonpathways.sh')+' '+str(ROOT/'tracked_entry.py')])
    ssh('bash -lc '+shlex.quote('; '.join(checks)),300)
    receipt['phase']='STAGED';write(RECEIPT,receipt)

def dispatch(store,receipt):
    current(store,receipt);evidence=verify();saved=current(store,receipt)
    if time.time()-evidence['observed_at']>120:raise RuntimeError('Idle evidence expired')
    env=dict(TPU_NAME=TPU,TPU_ZONE=ZONE,TPU_WORKER_COUNT='1',TPU_ACCELERATOR='v6e-8',JOBMAN_QUEUE_NAME=QUEUE,
        JOB_ID=JOB,ATTEMPT='1',GRPO_WORKER='0',BUCKET_MOUNT='/home/rebecca/bucket',GRPO_SMOKE_ONLY='1',
        GEMMA_GRPO_HOST_OPTIMIZER='1',GEMMA_V6E8_SMOKE='1',WANDB_ENTITY='yec01764',WANDB_PROJECT='gsm8k-grpo-maxtext-tunix',WANDB_MODE='online')
    if os.environ.get('GEMMA_STAGED_SMOKE')=='1':env['GEMMA_STAGED_SMOKE']='1'
    if os.environ.get('JAX_EXPLAIN_CACHE_MISSES')=='1':env['JAX_EXPLAIN_CACHE_MISSES']='1'
    args=['python3',str(ROOT/'tracked_entry.py'),'--log',str(ROOT/(JOB+'.worker-0.log')),'--status',str(ROOT/(JOB+'.worker-0.status.json')),
        '--run-id',receipt['run_id'],'--job-id',JOB,'--worker','0','--total-steps','1','--wandb-project',env['WANDB_PROJECT'],
        '--wandb-run-name',JOB,'--',str(ROOT/'external_entry.sh'),TPU,CONFIG,JOB,OUTPUT,'1',QUEUE,'8']
    receipt['phase']='DISPATCHING';write(RECEIPT,receipt)
    ssh('bash -lc '+shlex.quote('set -eu; mkdir '+str(ROOT/(JOB+'.launch-once'))+'; nohup env '+
        shlex.join([k+'='+v for k,v in env.items()]+args)+' >/dev/null 2>&1 </dev/null &'))
    store.observe(saved['claim_token'],'RUNNING',detail=detail('preparing-runtime'))
    receipt['phase']='DISPATCHED';receipt['dispatched_at']=time.time();write(RECEIPT,receipt)
    status('DISPATCHED',run_id=receipt['run_id'])

def main():
    db=Database();store=ExternalRuns(db)
    with (db.root/(JOB+'.controller.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        proof=json.loads((ROOT/'v6e8-layout-audit-20260916/europe-validation.json').read_text())
        for name,digest in proof['source_sha256'].items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Validated payload changed: '+name)
        receipt=json.loads(RECEIPT.read_text()) if RECEIPT.exists() else None
        if receipt and receipt['phase'] in ('DISPATCHING','DISPATCHED'):
            status('INSPECT_EXISTING_ATTEMPT',run_id=receipt['run_id']);return
        if not receipt:
            current(store);status('VERIFYING')
            evidence=verify();receipt=claim(db,store,evidence)
        status('STAGING',run_id=receipt['run_id'])
        if receipt['phase']!='STAGED':stage(store,receipt)
        status('VERIFYING_BEFORE_DISPATCH',run_id=receipt['run_id'])
        dispatch(store,receipt)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        # Never print subprocess command output; it may include remote credentials.
        status('BLOCKED',error=type(exc).__name__+': '+(str(exc) if not isinstance(exc,subprocess.CalledProcessError) else 'bounded transport/remote command failed'))
        raise
