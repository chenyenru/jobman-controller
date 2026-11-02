"""Capacity-triggered, single-placement Gemma smoke. Never launches production."""
import argparse
import sys
sys.path.append('/home/rebecca/grpo-gsm8k-20260912')
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import yaml

from jobman.board import BoardRegistry, build_snapshot, default_registry_path, load_registry
from jobman.board_assignments import request_lock
from jobman.board_probe import _known_host_aliases
from jobman.database import Database
from jobman.external import ExternalRuns
import launch_gemma_central as multi
from launch_qwen_pair import atomic_text, sha256
ROOT=Path(__file__).resolve().parent

EXPERIMENT = 'gemma4-base-grpo-v6e32-auto-smoke-20260916'
JOB = EXPERIMENT+'-v5p64-20260917'
REGION = 'us-east5'
BUCKET = 'rebecca_east5'
EXACT_TARGET = None
CONFIG = 'rl_gsm8k_gemma4_26b_a4b_base_start.yml'
ACTIVE = {'LAUNCHING','RUNNING','UNKNOWN'}
STATE_DIR = Path('/home/rebecca/.local/state/gemma-v6e32-smoke-auto')
STATE = STATE_DIR/'status.json'
MANIFEST = ROOT/'launch-manifest.json'
KEY = Path('/home/rebecca/.ssh/google_compute_engine')
HOSTS = Path('/home/rebecca/.ssh/google_compute_known_hosts')
OUTPUT = 'gs://rebecca_east5/afterpretraining/grpo-gsm8k/smoke/'+JOB
CHECKPOINT = 'gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/_CHECKPOINT_METADATA'


def command(args, timeout=120):
    return subprocess.run(args,check=True,capture_output=True,text=True,timeout=timeout).stdout


def verify_regional_checkpoint():
    # Exact bounded GETs avoid the demonstrated 120-second gcloud startup
    # timeout. Reuse the same cached identity; no credential files or copies.
    from urllib.request import Request
    from urllib.parse import quote
    sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
    from board_cloud_reader import ExactTpuReader, _request_json
    if REGION!='us-east5' or BUCKET!='rebecca_east5' or not CHECKPOINT.startswith('gs://'+BUCKET+'/'):
        raise RuntimeError('Unauthorized checkpoint location')
    headers={'Authorization':'Bearer '+ExactTpuReader()._token()}
    base='https://storage.googleapis.com/storage/v1/b/'+BUCKET
    bucket=_request_json(Request(base+'?fields=location',headers=headers),20)
    if bucket.get('location')!=REGION.upper():raise RuntimeError('Checkpoint bucket region mismatch')
    obj=CHECKPOINT[len('gs://'+BUCKET+'/'):]
    metadata=_request_json(Request(base+'/o/'+quote(obj,safe='')+'?alt=media',headers=headers),20)
    if not metadata.get('item_handlers') or not metadata.get('commit_timestamp_nsecs'):
        raise RuntimeError('Regional checkpoint is not committed')
    return metadata


def read_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(state, phase, **fields):
    previous=(state.get('phase'),state.get('reason'))
    state.update(fields,phase=phase,checked_at=time.time())
    atomic_text(STATE,json.dumps(state,indent=2)+'\n')
    if previous != (phase,state.get('reason')):
        print(json.dumps({k:state.get(k) for k in ('phase','reason','run_id','resource_id','tpu_name')}),flush=True)


def eligible(row):
    return (row.get('accelerator')=='v5p-64' and row.get('zone','').rsplit('-',1)[0]==REGION
            and (EXACT_TARGET is None or (row.get('resource_id'),row.get('tpu_name'))==EXACT_TARGET)
            # Exact live describe() below verifies readiness before any access or claim.
            and not row.get('job_id')
            and (row.get('reservation',{}).get('kind')=='NONE' or
                 (row.get('reservation',{}).get('kind')=='ASSIGNMENT' and
                  row.get('reservation',{}).get('experiment_id')==EXPERIMENT))
            and row.get('reservation',{}).get('confirmed') is True)


def retry_allowed(rows,state):
    return not rows or (set(state.get('retired_run_ids',[]))=={r['run_id'] for r in rows}
                        and all(r['state']=='LOST' for r in rows))


def snapshot(db):
    return build_snapshot(db,load_registry(default_registry_path(db)))


def validate_node(identity,node):
    if (identity.get('project')!='vision-mix' or identity.get('accelerator')!='v5p-64'
            or identity['zone'].rsplit('-',1)[0]!=REGION
            or (EXACT_TARGET is not None and identity['tpu_name']!=EXACT_TARGET[1])
            or node.get('name','').rsplit('/',1)[-1]!=identity['tpu_name']
            or node.get('acceleratorType')!='v5p-64' or node.get('state')!='READY'
            or node.get('health')!='HEALTHY' or len(node.get('networkEndpoints',[]))!=8):
        raise RuntimeError('Exact TPU is not a healthy 8-worker east5 v5p-64')


def describe(identity):
    # Reuse the controller's exact REST reader; gcloud Python startup caused
    # both worker probes to exceed their 45-second transport deadline.
    sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
    from board_cloud_reader import ExactTpuReader
    node=ExactTpuReader().describe(identity)
    validate_node(identity,node)
    return node


def idle_runner(identity,node,aliases):
    def run(args, **kwargs):
        prefix=['gcloud','compute','tpus','tpu-vm']
        if (args[:4]!=prefix or '--project='+identity['project'] not in args
                or '--zone='+identity['zone'] not in args):
            raise ValueError('Unexpected idle probe cloud identity')
        if args[4]=='describe' and args[5]==identity['tpu_name']:
            current=describe(identity)
            if any(current[k]!=node[k] for k in ('id','createTime','networkEndpoints')):
                raise ValueError('Exact TPU changed during direct idle probe')
            return subprocess.CompletedProcess(args,0,json.dumps(current),'')
        if args[4]!='ssh' or args[5]!='rebecca@'+identity['tpu_name']:
            raise ValueError('Unexpected idle probe command')
        worker=int(next(a.split('=',1)[1] for a in args if a.startswith('--worker=')))
        if not 0<=worker<8:
            raise ValueError('Unexpected idle probe worker')
        script=next(a.split('=',1)[1] for a in args if a.startswith('--command='))
        options,host=ssh_args(node,aliases,worker)
        # Preserve the existing sudo worker probe verbatim, strict host trust,
        # response validation and before/after cloud generation checks.
        return subprocess.run(['ssh','-T',*options,host,script],**kwargs)
    return run


def configure(identity,rid):
    multi.RUN.update(resource=rid,tpu=identity['tpu_name'],zone=identity['zone'],
                     accelerator='v5p-64',workers=8,queue=identity['queue_name'])


def trust(identity,node):
    try:
        return _known_host_aliases(node,8,HOSTS)
    except ValueError as error:
        if ' is missing;' not in str(error):
            raise
    # First contact only; accept-new rejects changed keys. Never erase trust.
    command(['gcloud','compute','tpus','tpu-vm','ssh',identity['tpu_name'],
        '--project=vision-mix','--zone='+identity['zone'],'--worker=all','--quiet',
        '--ssh-flag=-oStrictHostKeyChecking=accept-new','--ssh-flag=-oConnectTimeout=30',
        '--command=true'],180)
    return _known_host_aliases(node,8,HOSTS)


def ssh_args(node,aliases,worker):
    ip=node['networkEndpoints'][worker]['accessConfig']['externalIp']
    return ['-i',str(KEY),'-o','BatchMode=yes','-o','ConnectTimeout=30',
            '-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no',
            '-o','UserKnownHostsFile='+str(HOSTS),'-o','HostKeyAlias='+aliases[worker],
            '-o','IdentitiesOnly=yes'], 'rebecca@'+ip


def remote(node,aliases,worker,script,timeout=120):
    options,host=ssh_args(node,aliases,worker)
    return command(['ssh','-T',*options,host,'bash -lc '+shlex.quote(script)],timeout)


def payload():
    proof=json.loads(MANIFEST.read_text())
    for name,digest in proof['validated_sources'].items():
        if sha256(Path(name))!=digest:
            raise RuntimeError('Validated source changed: '+name)
    for item in proof['files']:
        if sha256(Path(item['source']))!=item['sha256']:
            raise RuntimeError('Validated staged input changed: '+item['source'])
    return proof


def staging_receipt(state, proof):
    contract = dict(identity=state['identity'], cloud_node_id=state['cloud_node_id'],
                    cloud_create_time=state['cloud_create_time'],
                    files=sorted((item['destination'], item['sha256']) for item in proof['files']))
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def tracking(state,phase):
    ident=state['identity']
    return json.dumps(dict(phase=phase,launch='tracked-log-wrapper',tracking=dict(
        schema_version=1,root=str(ROOT),job_id=JOB,config_name=CONFIG,total_steps=1,
        wandb_project='gsm8k-grpo-maxtext-tunix',wandb_run_name=JOB,
        resource_id=state['resource_id'],tpu_name=ident['tpu_name'],zone=ident['zone'],
        accelerator='v5p-64',workers=8)))


def verify_adapter(state):
    sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
    from board_activity_observer import adapter_request
    ident=state['identity']
    adapter_request(dict(run_id='preflight',claim_token='preflight',experiment_id=EXPERIMENT,
        resource_id=state['resource_id'],tpu_name=ident['tpu_name'],created_at=time.time(),
        detail=tracking(state,'PREPARING')),ident)


def owned(db,state):
    runs=ExternalRuns(db).rows(EXPERIMENT)
    run=next((r for r in runs if r['run_id']==state['run_id']),None)
    if (not run or run['state'] not in ACTIVE or db.resource_observation_identity(state['resource_id'])!=state['identity']):
        raise RuntimeError('Exclusive claim or immutable placement changed')
    with db.connect() as connection:
        row=connection.execute('SELECT current_claim_token FROM experiment_shards WHERE experiment_id=? AND shard_id=?',
                               (EXPERIMENT,'gsm8k-grpo')).fetchone()
    if not row or row['current_claim_token']!=run['claim_token']:
        raise RuntimeError('Claim was fenced')
    return run


def claim(db,state,idle):
    with (db.root/'external-inference-controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with request_lock(db.root):
            if db.resource_observation_identity(state['resource_id'])!=state['identity']:
                raise RuntimeError('Resource changed before claim')
            rows=snapshot(db)['resources']
            if not any(r['resource_id']==state['resource_id'] and eligible(r) for r in rows):
                raise RuntimeError('Resource reservation changed')
            store=ExternalRuns(db)
            if not retry_allowed(store.rows(EXPERIMENT),state) or any(r['resource_id']==state['resource_id'] and r['state'] in ACTIVE for r in store.rows()):
                raise RuntimeError('Smoke already has an attempt or resource is owned')
            if time.time()-idle['observed_at']>120:
                raise RuntimeError('Idle evidence expired')
            registry=default_registry_path(db);data=yaml.safe_load(registry.read_text())
            existing=next((e for e in data['experiments'] if e['id']==EXPERIMENT),None)
            if existing is not None:
                if (not state.get('retired_run_ids') or existing.get('task_kind')!='training'
                        or not set(existing.get('compatible_accelerators',[])) <= {'v6e-32','v5p-16','v5p-32','v5p-64'}):
                    raise RuntimeError('Unexpected existing experiment recipe')
                existing['assigned_resource_ids']=[state['resource_id']]
                existing['allowed_regions']=sorted(set(existing['allowed_regions'])|{REGION})
                existing['compatible_accelerators']=sorted(set(existing['compatible_accelerators'])|{'v5p-64'})
                existing.setdefault('artifact_buckets',{})[REGION]=[BUCKET]
            else:
                data['experiments'].append(dict(id=EXPERIMENT,title='Gemma 4 additional v6e-32 one-update smoke',
                    task_kind='training',allowed_regions=[REGION],artifact_buckets={REGION:[BUCKET]},
                    compatible_accelerators=['v5p-64'],assigned_resource_ids=[state['resource_id']],priority='normal'))
            BoardRegistry.model_validate(data)
            atomic_text(registry,yaml.safe_dump(data,sort_keys=False))
            db.register_experiment_shards(EXPERIMENT,['gsm8k-grpo'])
            run=store.claim(EXPERIMENT,'gsm8k-grpo',state['resource_id'],expected_tpu_name=state['identity']['tpu_name'])
            state['run_id']=run['run_id']
            save(state,'CLAIMED',reason='Exclusive claim acquired; runtime staging pending')
            store.observe(run['claim_token'],'UNKNOWN',detail=tracking(state,'STAGING'))


def stage_worker(node,aliases,worker,files):
    # Hash exact local paths; copy only missing/changed files on each worker.
    specs=[dict(destination=f['destination'],sha256=f['sha256']) for f in files]
    probe='''import hashlib,json
from pathlib import Path
specs=json.loads(%r)
missing=[]
for i,s in enumerate(specs):
 p=Path(s['destination'])
 if not p.is_file() or hashlib.file_digest(p.open('rb'),'sha256').hexdigest()!=s['sha256']:missing.append(i)
print(json.dumps(missing))
''' % json.dumps(specs)
    # System Python may be 3.10, which has no hashlib.file_digest.
    probe=probe.replace("hashlib.file_digest(p.open('rb'),'sha256').hexdigest()", "hashlib.sha256(p.read_bytes()).hexdigest()")
    missing=json.loads(remote(node,aliases,worker,'python3 -c '+shlex.quote(probe)))
    options,host=ssh_args(node,aliases,worker)
    for index in missing:
        item=files[index];destination=Path(item['destination'])
        remote(node,aliases,worker,'mkdir -p '+shlex.quote(str(destination.parent)))
        command(['scp',*options,item['source'],host+':'+str(destination)],300)
    if json.loads(remote(node,aliases,worker,'python3 -c '+shlex.quote(probe))):
        raise RuntimeError('Worker payload hash mismatch')
    remote(node,aliases,worker,'chmod 600 /home/rebecca/.netrc; chmod 700 '+
        shlex.join([str(ROOT/n) for n in ('tracked_entry.py','external_entry.sh','run_nonpathways.sh')]))


def worker_command(state,worker):
    identity=state['identity'];prefix=str(ROOT/(JOB+f'.worker-{worker}'))
    env=dict(TPU_NAME=identity['tpu_name'],TPU_ZONE=identity['zone'],TPU_WORKER_COUNT='8',
        TPU_ACCELERATOR='v5p-64',JOBMAN_QUEUE_NAME=identity['queue_name'],JOB_ID=JOB,ATTEMPT='1',
        GRPO_WORKER=str(worker),BUCKET_MOUNT='/home/rebecca/bucket',GRPO_SMOKE_ONLY='1',
        GEMMA_V5P64_AUTO_SMOKE='1',GEMMA_GRPO_HOST_OPTIMIZER='0',WANDB_ENTITY='yec01764',
        WANDB_PROJECT='gsm8k-grpo-maxtext-tunix',WANDB_MODE='online',UV_HTTP_TIMEOUT='120',UV_HTTP_RETRIES='5')
    args=['python3',str(ROOT/'tracked_entry.py'),'--log',prefix+'.log','--status',prefix+'.status.json',
        '--run-id',state['run_id'],'--job-id',JOB,'--worker',str(worker),'--total-steps','1',
        '--wandb-project','gsm8k-grpo-maxtext-tunix','--wandb-run-name',JOB,'--','bash',str(ROOT/'external_entry.sh'),
        identity['tpu_name'],CONFIG,JOB,OUTPUT,'8',identity['queue_name'],'4']
    return ('set -eu\nmkdir '+shlex.quote(prefix+'.launch-once')+'\nnohup env '+
            shlex.join([k+'='+v for k,v in env.items()]+args)+' >/dev/null 2>&1 </dev/null &\n'+
            'echo $! > '+shlex.quote(prefix+'.pid')+'\n')


def run_once():
    STATE_DIR.mkdir(parents=True,exist_ok=True)
    with (STATE_DIR/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=read_state()
        if state.get('phase') in {'DISPATCHED','NEEDS_ATTENTION','DISPATCHING'}:
            if state['phase']=='DISPATCHING':
                save(state,'NEEDS_ATTENTION',reason='Dispatch was interrupted; inspect all worker launch markers before any retry')
            return
        db=Database()
        proof=payload()
        if not state.get('run_id'):
            prior = ExternalRuns(db).rows(EXPERIMENT)
            if not retry_allowed(prior,state):
                save(state,'NEEDS_ATTENTION',reason='Existing smoke attempt without matching local receipt; inspect instead of duplicating')
                return
            candidates=[r for r in snapshot(db)['resources'] if eligible(r)]
            errors=[]
            for row in candidates:
                identity=db.resource_observation_identity(row['resource_id'])
                candidate=dict(resource_id=row['resource_id'],tpu_name=identity['tpu_name'],identity=identity,
                               retired_run_ids=state.get('retired_run_ids',[]))
                try:
                    node=describe(identity);aliases=trust(identity,node)
                    candidate.update(cloud_node_id=node["id"],cloud_create_time=node["createTime"])
                    configure(identity,row['resource_id']);idle=multi.verify_central_idle(db,runner=idle_runner(identity,node,aliases))
                    verify_adapter(candidate)
                    metadata=verify_regional_checkpoint()
                    # Metadata reads can consume the idle evidence lifetime.
                    if time.time()-idle['observed_at']>90:idle=multi.verify_central_idle(db,runner=idle_runner(identity,node,aliases))
                    claim(db,candidate,idle);state=candidate;break
                except Exception as error:
                    if candidate.get('run_id'):
                        raise
                    errors.append(row['resource_id']+': '+str(error)[:400])
            if not state.get('run_id'):
                save(state,'WAITING_FOR_CAPACITY',reason='No eligible '+REGION+' v5p-64 passed readiness/access/idle checks',candidate_errors=errors)
                return
        run=owned(db,state);identity=state['identity'];node=describe(identity)
        if node['id']!=state['cloud_node_id'] or node['createTime']!=state['cloud_create_time']:
            raise RuntimeError('Claimed physical TPU identity changed')
        aliases=trust(identity,node)
        configure(identity,state['resource_id'])
        receipt = staging_receipt(state, proof)
        if not state.get('staged') or state.get('staging_receipt') != receipt:
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda w:stage_worker(node,aliases,w,proof['files']),range(8)))
            save(state,'STAGED',staged=True,staging_receipt=receipt,reason='All 8 worker payloads hash-verified')
        idle=multi.verify_central_idle(db,runner=idle_runner(identity,node,aliases))
        current=describe(identity)
        if current['id']!=node['id'] or current['networkEndpoints']!=node['networkEndpoints']:
            raise RuntimeError('TPU worker identity changed after staging')
        run=owned(db,state)
        if time.time()-idle['observed_at']>120:raise RuntimeError('Final idle evidence expired')
        # Commit before sending any launch command. An ambiguous dispatch is
        # never automatically resent, even if only a subset of workers started.
        save(state,'DISPATCHING',reason='Single-use dispatch committed; no automatic redispatch')
        ExternalRuns(db).observe(run['claim_token'],'UNKNOWN',detail=tracking(state,'LAUNCHING'))
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda w:remote(node,aliases,w,worker_command(state,w)),range(8)))
        time.sleep(5)
        def check(worker):
            p=str(ROOT/(JOB+f'.worker-{worker}.status.json'))
            status=json.loads(remote(node,aliases,worker,'cat '+shlex.quote(p)))
            if (status.get('run_id')!=state['run_id'] or status.get('job_id')!=JOB
                    or status.get('worker')!=worker or status.get('state')!='RUNNING'):
                raise RuntimeError('Worker '+str(worker)+' failed to establish matching tracked status')
            return status
        with ThreadPoolExecutor(max_workers=8) as pool:statuses=list(pool.map(check,range(8)))
        atomic_text(STATE_DIR/'workers-started.json',json.dumps(statuses,indent=2)+'\n')
        ExternalRuns(db).observe(run['claim_token'],'RUNNING',detail=tracking(state,'PREPARING_RUNTIME'))
        save(state,'DISPATCHED',reason='All 8 tracked workers started; smoke not yet passed',started_at=time.time())
        atomic_text(STATE_DIR/'dispatched',state['run_id']+'\n')


def main():
    try:run_once()
    except BlockingIOError:return
    except Exception as error:
        state=read_state()
        # Preserve an existing claim/staging. Only retry definite pre-dispatch
        # setup failures; runtime failure/uncertain dispatch requires inspection.
        phase='NEEDS_ATTENTION' if state.get('phase') in {'DISPATCHING','DISPATCHED'} else state.get('phase','WAITING_FOR_CAPACITY')
        if isinstance(error,RuntimeError) and ('changed' in str(error) or 'fenced' in str(error)):
            phase='NEEDS_ATTENTION'
        save(state,phase,reason=str(error)[:1200])


if __name__=='__main__':main()
