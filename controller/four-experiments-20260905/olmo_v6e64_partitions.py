"""Conditional shared-TPU policy. No provisioning, destructive takeover or GCS I/O."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

REPO = Path('/home/rebecca/repo/AfterPretraining')
if str(REPO) not in sys.path: sys.path.append(str(REPO))
from posttraining.tpu_partition import validate_layout, partition, validate_partition

SFT = 'olmo3-base-posttraining98k-sft-20260906'
RLVR = 'posttraining88k-rlvr-grpo-20260905'
EXPERIMENTS = (SFT,RLVR)
ACTIVE = {'LAUNCHING','RUNNING','UNKNOWN'}


def binding_path(db):
    return db.root/'olmo-v6e64-partitions'/'binding.json'


def overlay_inventory(db,snapshot,resources,experiment_id=None):
    path=binding_path(db)
    if not path.is_file():
        prepared=db.root/'olmo-v6e64-partitions'/'prepared.json'
        if not prepared.is_file():return resources
        from jobman.external import ExternalRuns
        blocked=set()
        for exp in EXPERIMENTS:
            history=training_rows(ExternalRuns(db),exp)
            if not history:continue
            base=db.root/('sft-recovery' if exp==SFT else 'rlvr-controller')/'runs'
            if (base/history[-1]['run_id']/'partition-handoff.json').is_file():blocked.add(exp)
        return {k:r for k,r in resources.items() if r.get('experiment_id') not in blocked}
    value=json.loads(path.read_text())
    if value.get('status')!='VALIDATED': return resources
    layout=validate_layout(value['layout'])
    receipt=Path(value['isolation_receipt']['path']).read_bytes()
    if hashlib.sha256(receipt).hexdigest()!=value['isolation_receipt']['sha256']:
        raise RuntimeError('shared TPU isolation receipt changed')
    proof=json.loads(receipt)
    if proof.get('status')!='COMPLETE' or proof.get('layout')!=layout:
        raise RuntimeError('shared TPU lacks a matching two-group isolation proof')
    rid=layout['resource']['resource_id']
    parent=next((r for r in snapshot['resources'] if r['resource_id']==rid),None)
    if parent is None or parent['tpu_name']!=layout['resource']['tpu_name']:
        # A stale binding must never authorize a replacement incarnation.
        return {k:r for k,r in resources.items() if r.get('experiment_id') not in EXPERIMENTS}
    queue=next(q for q in snapshot['queues'] if q['name']==parent['queue'])
    if (queue['project']!=layout['resource']['project'] or queue['zone']!=layout['resource']['zone']
            or parent['accelerator']!='v6e-64'):
        raise RuntimeError('shared TPU queue identity changed')
    holds={j['job_id'] for e in snapshot['experiments'] for j in e['jobs'] if j['role']=='CAPACITY_REQUEST'}
    targets=EXPERIMENTS if experiment_id is None else (experiment_id,)
    result={k:r for k,r in resources.items() if r.get('experiment_id') not in targets}
    # SFT inventory contains several experiments and only SFT belongs in it;
    # RLVR requests its own overlay with an explicit experiment ID.
    for exp in targets:
        if exp not in EXPERIMENTS or (experiment_id is None and exp!=SFT): continue
        e=next((e for e in snapshot['experiments'] if e['experiment_id']==exp),None)
        if e is None or e['lifecycle']!='ACTIVE': continue
        result[rid]=dict(parent,**{k:layout['resource'][k] for k in ('project','zone','accelerator')},
                         experiment_id=exp,lifecycle='ACTIVE',capacity_hold=parent.get('job_id') in holds,
                         partition=partition(layout,EXPERIMENTS.index(exp)))
    return result


def auxiliary_run(run):
    if not run.get('placement_json'): return False
    return json.loads(run['placement_json']).get('purpose')=='hardware-validation'


def training_rows(store,experiment_id):
    return [r for r in store.rows(experiment_id) if not auxiliary_run(r)]


def validate_isolation_receipt(layout,reports):
    validate_layout(layout)
    if len(reports)!=16: raise ValueError('all sixteen isolation reports are required')
    seen=set()
    for r in reports:
        group,rank=r['group'],r['rank']
        if type(group) is not int or type(rank) is not int or group not in (0,1) or not 0<=rank<8:
            raise ValueError('invalid group/rank')
        if (group,rank) in seen: raise ValueError('duplicate isolation report')
        seen.add((group,rank))
        w=layout['groups'][group][rank]
        if (r.get('physical_worker')!=w['worker'] or r.get('boot_id')!=w['boot_id']
                or r.get('process_count')!=8 or r.get('device_count')!=32 or r.get('local_device_count')!=4
                or r.get('sentinel_sum')!=8*(1000*(group+1))+28
                or r.get('rounds')!=3):
            raise ValueError('independent 32-chip collective isolation was not proved')
    return dict(status='COMPLETE',layout=layout,reports=reports)


def isolation_probe(db,resource,node,*,launch):
    """Reserve one idle parent for a bounded two-group test, never for training."""
    import concurrent.futures
    import shlex
    import subprocess
    import time
    from jobman.external import ExternalRuns
    from posttraining.tpu_partition import make_layout,digest
    from rlvr_controller_launcher import partition_environment,partition_command
    import base64
    store=ExternalRuns(db)
    if any(r['resource_id']==resource['resource_id'] and r['state'] in ACTIVE for r in store.rows()):
        raise RuntimeError('parent TPU already has a live or uncertain external owner')
    endpoints=node.get('networkEndpoints',[])
    if (node.get('state')!='READY' or node.get('health')!='HEALTHY'
            or node.get('acceleratorType')!='v6e-64' or len(endpoints)!=16):
        raise RuntimeError('v6e-64 must be READY and HEALTHY with sixteen endpoints')
    def ssh(index,command,timeout=60):
        out=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',resource['tpu_name'],
            '--project='+resource['project'],'--zone='+resource['zone'],'--worker='+str(index),
            '--command='+command],capture_output=True,text=True,timeout=timeout)
        if out.returncode:raise RuntimeError('partition SSH failed: '+out.stderr[-700:])
        return out.stdout
    # Require both an empty device-holder set and absence of a deferred trainer.
    audit="""import glob,json,subprocess
from pathlib import Path
paths=glob.glob('/dev/vfio/[0-9]*')
assert len(paths)==4
p=subprocess.run(['sudo','-n','fuser',*paths],capture_output=True,text=True)
assert p.returncode==1 and not p.stdout.strip() and not p.stderr.strip()
p=subprocess.run(['pgrep','-af','posttraining[.]|jobman-sft-|jobman-rlvr-|rlvr-validation-'],capture_output=True,text=True)
assert p.returncode==1
print('IDLE='+Path('/proc/sys/kernel/random/boot_id').read_text().strip())
"""
    def idle(index):
        encoded=base64.b64encode(audit.encode()).decode()
        out=ssh(index,'python3 -c '+shlex.quote('import base64;exec(base64.b64decode('+repr(encoded)+'))'))
        return next(x.split('=',1)[1] for x in out.splitlines() if x.startswith('IDLE='))
    with concurrent.futures.ThreadPoolExecutor(16) as pool:boots=list(pool.map(idle,range(16)))
    if len(set(boots))!=16:raise RuntimeError('all worker boot identities must be distinct')
    if not launch:return dict(status='ELIGIBLE_ISOLATION',resource_id=resource['resource_id'])
    internal='olmo-v6e64-isolation-20260908'
    shard=digest(dict(resource=resource['resource_id'],boots=boots))
    db.register_experiment_shards(internal,[shard])
    run=store.claim(internal,shard,resource['resource_id'],expected_tpu_name=resource['tpu_name'])
    root=db.root/'olmo-v6e64-partitions'/run['run_id'];root.mkdir(parents=True,exist_ok=False)
    remote='/home/rebecca/olmo-v6e64-isolation-'+run['run_id']
    files=[REPO/'posttraining/tpu_partition.py',Path(__file__).with_name('v6e64_isolation_worker.py')]
    prefix=("test -x /home/rebecca/.local/bin/uv || "
            "(curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/home/rebecca/.local/bin sh)")
    python='/home/rebecca/.local/bin/uv run --isolated --python 3.12 --with '+shlex.quote('jax[tpu]==0.9.2')+' --no-project python '
    def prepare(index):
        ssh(index,'test "$(cat /proc/sys/kernel/random/boot_id)" = '+shlex.quote(boots[index])+
            ' && mkdir -p '+shlex.quote(remote)+' && ('+prefix+')',timeout=120)
        out=subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',*[str(p) for p in files],
            resource['tpu_name']+':'+remote+'/', '--project='+resource['project'],
            '--zone='+resource['zone'],'--worker='+str(index)],capture_output=True,text=True,timeout=120)
        if out.returncode:raise RuntimeError('isolation source staging failed')
        out=ssh(index,'PHYSICAL_WORKER='+str(index)+' '+python+shlex.quote(remote+'/v6e64_isolation_worker.py')+' discover',timeout=600)
        value=json.loads(next(x.split('=',1)[1] for x in out.splitlines() if x.startswith('PARTITION_RESULT=')))
        if value['boot_id']!=boots[index]:raise RuntimeError('worker changed while discovering topology')
        value['address']=endpoints[index]['ipAddress']
        return value
    try:
        with concurrent.futures.ThreadPoolExecutor(16) as pool:workers=list(pool.map(prepare,range(16)))
        layout=make_layout(resource,workers)
        def collective(item):
            group,rank=item;p=partition(layout,group);r=dict(resource,partition=p)
            physical=validate_partition(p)[rank]['worker']
            command=partition_command(r,rank,python+shlex.quote(remote+'/v6e64_isolation_worker.py')+' collective')
            out=ssh(physical,command,timeout=900)
            return json.loads(next(x.split('=',1)[1] for x in out.splitlines() if x.startswith('PARTITION_RESULT=')))
        with concurrent.futures.ThreadPoolExecutor(16) as pool:
            reports=list(pool.map(collective,[(g,i) for g in (0,1) for i in range(8)]))
        receipt=validate_isolation_receipt(layout,reports)
        with concurrent.futures.ThreadPoolExecutor(16) as pool:after=list(pool.map(idle,range(16)))
        if after!=boots:raise RuntimeError('worker changed after the isolation test')
        raw=json.dumps(receipt,sort_keys=True,separators=(',',':')).encode()
        receipt_path=root/'isolation.json';receipt_path.write_bytes(raw)
        store.observe(run['run_id'],'RUNNING',output_uri=str(receipt_path),output_checksum=hashlib.sha256(raw).hexdigest(),
                      detail='Both disjoint eight-host collectives passed; all sixteen workers idle afterward.')
        return dict(status='COMPLETE',parent_lease=run['run_id'],layout=layout,isolation_receipt=dict(path=str(receipt_path),sha256=hashlib.sha256(raw).hexdigest()))
    except Exception as exc:
        store.observe(run['run_id'],'UNKNOWN',detail='Isolation test uncertain; parent ownership retained: '+str(exc)[-1000:])
        raise


def activate_binding(db,prepared):
    """Publish an exact target and fresh regional artifacts without changing recipes."""
    from jobman.external import ExternalRuns
    from posttraining.tpu_partition import digest
    import rlvr_recovery as rlvr
    import rlvr_controller_launcher as launcher
    from build_rlvr_capsule import capsule,immutable
    history=training_rows(ExternalRuns(db),RLVR)
    if any(r['state'] in ACTIVE for r in history):
        raise RuntimeError('RLVR predecessor must be positively fenced before migration')
    verified_prepared(prepared)
    layout=validate_layout(prepared['layout'])
    target=dict(layout['resource'],experiment_id=RLVR,partition=partition(layout,1))
    plan,previous,artifacts=rlvr.base_plan(rlvr.plan_path_for(RLVR))
    config=json.loads(artifacts['config'])
    policy=launcher.regional_policy(target)
    source=capsule()
    code=Path(launcher.__file__).read_bytes()
    root=db.root/'olmo-v6e64-partitions'/digest(layout)/'artifacts'
    original_checkpoint_dir=config['checkpoint_dir']
    config.update(zone=target['zone'],source_sha256=hashlib.sha256(source).hexdigest(),
                  checkpoint_dir='gs://'+policy['bucket']+'/afterpretraining/rlvr/olmo3-base-rlzero-partition-'+digest(layout)[:16])
    if history:
        if target['zone'].rsplit('-',1)[0]!=plan['zone'].rsplit('-',1)[0]:
            raise RuntimeError('RLVR checkpoints require a v6e-64 in their existing region')
        config['checkpoint_dir']=original_checkpoint_dir
    payloads=dict(source=source,config=json.dumps(config,sort_keys=True,separators=(',',':')).encode(),controller_launcher=code)
    plan={k:v for k,v in plan.items() if k!='production_validation'}
    plan.update(target,reserved_resource_id=target['resource_id'],state='PENDING_HARDWARE_VALIDATION')
    plan['deployment']['contract']=launcher.topology(target)['contract']
    plan['durability']['regional_checkpoint_prefix']=config['checkpoint_dir']
    plan['reason']='Two simultaneous disjoint 32-chip groups requested; independent physical isolation passed; RLVR full-state validation remains mandatory.'
    for name,data in payloads.items():
        path=root/(name+'-'+hashlib.sha256(data).hexdigest()+('.tar.gz' if name=='source' else '.json' if name=='config' else '.py'))
        immutable(path,data)
        plan['deployment'][name]=dict(path=str(path),sha256=hashlib.sha256(data).hexdigest())
    candidate=root/'plan.json';immutable(candidate,rlvr.canonical(plan))
    rlvr.base_plan(candidate)
    if history:
        producer_plan,_,_=rlvr.validated_plan(rlvr.Adapter(db).run_dir(history[-1])/'plan.json')
        compatible_resume_plan(plan,producer_plan)
    bound=dict(status='VALIDATED',layout=layout,isolation_receipt=prepared['isolation_receipt'],
               experiment_groups={SFT:0,RLVR:1},max_active_placements_per_experiment=1)
    # Serialized by the fleet lock. A partial write cannot authorize a launch:
    # the plan pins the parent; inventory requires the independent binding.
    live=rlvr.plan_path_for(RLVR)
    if live.read_bytes()!=previous:raise RuntimeError('RLVR plan changed during binding preparation')
    backup=root/'previous-plan.json';immutable(backup,previous)
    import os
    temp=live.with_suffix('.partition.tmp');temp.write_bytes(rlvr.canonical(plan));os.replace(temp,live)
    path=binding_path(db);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(bound,sort_keys=True));os.replace(temp,path)
    if prepared.get('parent_lease'):
        proof=prepared['isolation_receipt']
        ExternalRuns(db).observe(prepared['parent_lease'],'SUCCEEDED',output_uri=proof['path'],output_checksum=proof['sha256'],
            detail='Physical isolation verified and both exact worker-group assignments published.')
    return dict(status='BOUND',resource_id=target['resource_id'],experiments=list(EXPERIMENTS))


def tick(db,*,launch=False):
    import subprocess,time
    from jobman.external import ExternalRuns
    from jobman.board import build_snapshot,load_registry
    from posttraining.tpu_partition import digest
    policy=db.root/'olmo-v6e64-partitions'/'policy.json'
    if not policy.is_file():return []
    settings=json.loads(policy.read_text())
    if settings.get('enabled') is not True:return []
    if binding_path(db).exists():return [dict(status='BOUND',reason='Worker-group assignment is already published.')]
    root=policy.parent;prepared_path=root/'prepared.json'
    store=ExternalRuns(db)
    history=training_rows(store,RLVR)
    import sft_recovery as sft
    sft_history=[r for r in store.rows(SFT) if r['shard_id']==sft.shard_for(SFT)]
    if sft_history and sft_history[-1]['state']=='SUCCEEDED':
        return [dict(status='COMPLETE',reason='SFT is already complete; duplicate training is disabled.')]
    if settings.get('start_on_v6e32_first') and not all(
            native32_started(db,rows) for rows in (sft_history,history)):
        return [dict(status='WAIT_V6E32_TRAINING',reason='Start both experiments on native v6e-32 before considering the shared v6e-64.') ]
    required_region=None
    if history:
        import rlvr_recovery as rlvr
        old_plan,_,_=rlvr.validated_plan(rlvr.Adapter(db).run_dir(history[-1])/'plan.json')
        required_region=old_plan['zone'].rsplit('-',1)[0]
        if history[-1]['state']=='SUCCEEDED':return [dict(status='COMPLETE',reason='RLVR is already complete; duplicate training is disabled.')]
    snapshot=build_snapshot(db,load_registry(db.root/'control-board.yaml'))
    prepared=json.loads(prepared_path.read_text()) if prepared_path.is_file() else None
    if prepared is None:
        queues={q['name']:q for q in snapshot['queues']}
        holds={j['job_id'] for e in snapshot['experiments'] for j in e['jobs'] if j['role']=='CAPACITY_REQUEST'}
        candidates=[dict(r,project=queues[r['queue']]['project'],zone=queues[r['queue']]['zone'])
                    for r in snapshot['resources'] if r.get('accelerator')=='v6e-64'
                    and queues[r['queue']]['project']=='vision-mix'
                    and queues[r['queue']]['zone'] in {'us-east5-b','asia-northeast1-b'}
                    and r.get('job_id') in holds and r.get('job_status')=='RUNNING']
        if required_region:candidates=[r for r in candidates if r['zone'].rsplit('-',1)[0]==required_region]
        if not candidates:return [dict(status='WAIT_CAPACITY',reason='No v6e-64 has a running capacity hold; existing pending requests are retained.')]
        blocker=prior_validation_blocker(db)
        if blocker:return [dict(status='WAIT_RLVR_VALIDATION',reason=blocker)]
        diagnostics=[]
        for target in sorted(candidates,key=lambda r:(r['zone']!='us-east5-b',r['resource_id'])):
            try:
                if any(r['state'] in ACTIVE and r['resource_id']==target['resource_id'] for r in store.rows()):
                    raise RuntimeError('Parent resource has a live or uncertain owner')
                out=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',target['tpu_name'],
                    '--project=vision-mix','--zone='+target['zone'],'--format=json'],capture_output=True,text=True,timeout=40)
                if out.returncode:raise RuntimeError('Exact parent TPU observation failed: '+out.stderr[-500:])
                node=json.loads(out.stdout)
                if node.get('name','').rsplit('/',1)[-1]!=target['tpu_name']:raise RuntimeError('TPU identity mismatch')
                prepared=isolation_probe(db,target,node,launch=launch)
                if prepared['status']!='COMPLETE':return [prepared]
                import os
                temp=prepared_path.with_suffix('.tmp')
                with temp.open('w') as stream:
                    stream.write(json.dumps(prepared,sort_keys=True));stream.flush();os.fsync(stream.fileno())
                os.replace(temp,prepared_path)
                break
            except Exception as exc:
                diagnostics.append(dict(status='BLOCKED_ISOLATION',resource_id=target['resource_id'],reason=str(exc)[-1200:]))
                if prepared is not None:
                    return diagnostics  # A failed durable preparation never authorizes a handoff.
        if prepared is None:return diagnostics
    if not launch:return [dict(status='ELIGIBLE_BINDING')]
    blocker=prior_validation_blocker(db)
    if blocker:return [dict(status='WAIT_RLVR_VALIDATION',reason=blocker)]
    guard_prepared_parent(db,prepared)
    rlvr_active=[r for r in history if r['state'] in ACTIVE]
    if rlvr_active:
        import rlvr_recovery as rlvr
        if len(rlvr_active)!=1:return [dict(status='WAIT_RLVR_OWNER',reason='RLVR ownership is ambiguous.')]
        run=rlvr_active[0];adapter=rlvr.Adapter(db)
        if (adapter.run_dir(run)/'partition-handoff.json').exists():
            return [dict(status='WAIT_RLVR_FENCE',reason='Full-state RLVR stop requested; awaiting positive absence fencing.')]
        _,resources=rlvr.inventory(db)
        resource=resources.get(run['resource_id'])
        if resource is None:return [dict(status='WAIT_RLVR_OWNER',reason='Exact RLVR assignment is unavailable.')]
        try:return [adapter.handoff_for_partition(resource,run,digest(prepared['layout']))]
        except Exception as exc:return [dict(status='WAIT_RLVR_CHECKPOINT',reason=str(exc)[-1200:])]
    active=[r for r in store.rows(SFT) if r['state'] in ACTIVE]
    if active:
        if len(active)!=1:return [dict(status='WAIT_SFT_OWNER',reason='SFT does not have one unambiguous owner.')]
        import sft_recovery as sft
        run=active[0]
        if run['shard_id']!=sft.shard_for(SFT):return [dict(status='WAIT_SFT_OWNER',reason='Non-canonical SFT owner must be retired first.')]
        adapter=sft.Adapter(db)
        intent=adapter.root/run['run_id']/'partition-handoff.json'
        if intent.exists():return [dict(status='WAIT_SFT_FENCE',reason='Checkpoint-preserving SFT stop requested; awaiting ordinary positive absence fencing.')]
        resource=sft.inventory(db).get(run['resource_id'])
        if resource is None:return [dict(status='WAIT_SFT_OWNER',reason='Exact current SFT assignment is unavailable.')]
        try:return [adapter.handoff_for_partition(resource,run,digest(prepared['layout']))]
        except Exception as exc:return [dict(status='WAIT_SFT_CHECKPOINT',reason=str(exc)[-1200:])]
    return [activate_binding(db,prepared)]


def reconcile_validation_leases(db,adapter):
    """A failed validation retains ownership until its controller and workers are absent."""
    from jobman.external import ExternalRuns
    from rlvr_recovery import validation_unit_state
    if getattr(adapter,'experiment_id',RLVR)!=RLVR:return
    store=ExternalRuns(db)
    for run in store.rows(RLVR):
        if run['state'] not in ACTIVE or not auxiliary_run(run):continue
        placement=json.loads(run['placement_json'])
        if validation_unit_state(placement['unit']) not in {'INACTIVE','FAILED'}:continue
        p=placement['partition'];resource=dict(p['layout']['resource'],experiment_id=RLVR,partition=p)
        try:observation=adapter.observe(resource)
        except Exception:continue
        if observation.get('state')=='ABSENT':
            store.observe(run['run_id'],'ABSENT',detail='Validation controller inactive and exact workers positively absent.',
                          now=observation['observed_at'])


def guard_prepared_parent(db,prepared):
    """Recheck the destination immediately before any current training is stopped."""
    import concurrent.futures,subprocess,shlex
    from jobman.external import ExternalRuns
    verified_prepared(prepared)
    layout=validate_layout(prepared['layout']);resource=layout['resource']
    lease=next((r for r in ExternalRuns(db).rows() if r['run_id']==prepared.get('parent_lease') and r['state'] in ACTIVE),None)
    if lease is None or lease['tpu_name']!=resource['tpu_name'] or lease['resource_id']!=resource['resource_id']:
        raise RuntimeError('Destination preparation lease is absent or fenced')
    identity=db.resource_observation_identity(resource['resource_id'])
    if identity is None or any(identity.get(k)!=resource[k] for k in ('tpu_name','project','zone','accelerator')):
        raise RuntimeError('Destination parent identity changed after isolation validation')
    base=['gcloud','compute','tpus','tpu-vm']
    flags=['--project='+resource['project'],'--zone='+resource['zone']]
    result=subprocess.run(base+['describe',resource['tpu_name'],*flags,'--format=json'],capture_output=True,text=True,timeout=40)
    if result.returncode:raise RuntimeError('Destination parent cloud state is uncertain')
    node=json.loads(result.stdout);eps=node.get('networkEndpoints',[])
    if node.get('state')!='READY' or node.get('health')!='HEALTHY' or node.get('acceleratorType')!='v6e-64' or len(eps)!=16:
        raise RuntimeError('Destination v6e-64 is no longer ready and healthy')
    def idle(worker):
        if eps[worker['worker']].get('ipAddress')!=worker['address']:
            raise RuntimeError('Destination endpoint changed after isolation validation')
        command=('test "$(cat /proc/sys/kernel/random/boot_id)" = '+shlex.quote(worker['boot_id'])
                 + " && python3 -c " + shlex.quote("import glob,subprocess; p=glob.glob('/dev/vfio/[0-9]*'); assert len(p)==4; r=subprocess.run(['sudo','-n','fuser',*p],capture_output=True); assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip()"))
        r=subprocess.run(base+['ssh',resource['tpu_name'],*flags,'--worker='+str(worker['worker']),'--command='+command],capture_output=True,text=True,timeout=60)
        if r.returncode:raise RuntimeError('Destination worker boot or idleness changed after isolation validation')
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        list(pool.map(idle,[w for g in layout['groups'] for w in g]))


def prior_validation_blocker(db):
    """Do not overlap an older unclaimed validation controller or its TPU workers."""
    import rlvr_recovery as rlvr
    from jobman.external import ExternalRuns
    if training_rows(ExternalRuns(db),RLVR):return None
    root=db.root/'rlvr-hardware-validation'
    if not root.is_dir():return None
    # This is the local Jobman state index, never a bucket or gcsfuse mount.
    for directory in root.iterdir():
        path=directory/'context.json'
        if not path.is_file():continue
        context=json.loads(path.read_text())
        resource=context.get('resource',{})
        if context.get('experiment_id')!=RLVR or resource.get('partition'):continue
        unit='jobman-rlvr-validation-'+directory.name[:24]
        state=rlvr.validation_unit_state(unit)
        if state not in {'INACTIVE','FAILED'}:
            return 'The existing RLVR validation controller is active or uncertain.'
        try:observation=rlvr.Adapter(db,experiment_id=RLVR).observe(resource)
        except Exception:return 'The previous RLVR validation workers have not been proved idle.'
        if observation.get('state')!='ABSENT':
            return 'The previous RLVR validation workers have not been proved idle.'
    return None


def compatible_resume_plan(current,producer):
    """Topology routing can change; training semantics and checkpoint region cannot."""
    import rlvr_recovery as rlvr
    from rlvr_controller_launcher import logical_accelerator
    if current['zone'].rsplit('-',1)[0]!=producer['zone'].rsplit('-',1)[0]:
        raise RuntimeError('RLVR full-state checkpoints cannot move across regions')
    if logical_accelerator(current)!=logical_accelerator(producer):
        raise RuntimeError('RLVR resume requires the same logical accelerator topology')
    for key in ('starting_model','dataset','training_schedule'):
        if current[key]!=producer[key]:raise RuntimeError('RLVR resume would change '+key)
    configs=[json.loads(rlvr.verified_artifact(p['deployment']['config'])) for p in (current,producer)]
    for key in ('recipe','learning_rate','beta','prompt_cap','worker_count','mesh','checkpoint_dir'):
        if configs[0].get(key)!=configs[1].get(key):raise RuntimeError('RLVR resume would change '+key)


def verified_prepared(prepared):
    proof=prepared['isolation_receipt']
    raw=Path(proof['path']).read_bytes()
    if len(raw)>256*1024 or hashlib.sha256(raw).hexdigest()!=proof['sha256']:
        raise RuntimeError('Destination isolation receipt is missing, changed or oversized')
    value=json.loads(raw)
    expected=validate_isolation_receipt(prepared['layout'],value.get('reports',[]))
    if value!=expected:raise RuntimeError('Destination isolation receipt does not prove both groups')
    return value


def native32_started(db,rows):
    for run in rows:
        if run.get('placement_json') or run['state']!='RUNNING':continue
        try:detail=json.loads(run.get('detail') or '{}')
        except (ValueError,TypeError):continue
        identity=db.resource_observation_identity(run['resource_id'])
        if (identity and identity.get('accelerator')=='v6e-32'
                and identity.get('tpu_name')==run['tpu_name']
                and detail.get('phase')=='training' and detail.get('assigned_work_active') is True):
            return True
    return False
