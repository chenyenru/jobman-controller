
import sys
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
from instance_retry import select as retry_select, permitted as retry_permitted
"""Continue this experiment on existing idle, registered us-east5-b v6e-32s.
No provisioning, occupant termination, or inference-capacity reclamation.
"""
from pathlib import Path
import concurrent.futures,fcntl,hashlib,importlib,json,netrc,shlex,subprocess,sys,tarfile,time
import yaml
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board import BoardRegistry,default_registry_path
R=Path(__file__).resolve().parent
EXPERIMENT='qwen3vl-2b-geo3k-verl-parity-20260919'
STATUS=R/'capacity-continuation.json'
PYTHON='/home/rebecca/.venvs/jobman-v4/bin/python'
KEY='/home/rebecca/.ssh/google_compute_engine'
ZONE='us-east5-b'
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
from recovery_failures import count_loss,preempted
from claim_recovery import observe_absence

REGIONS={'us-east5-b':'rebecca_east5','europe-west4-a':'rebecca_europe_west4','us-central1-b':'rebecca_central1'}

def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)
def status(phase,**kwargs):
    value=dict(phase=phase,at=time.time(),**kwargs);write(STATUS,value);print(json.dumps(value),flush=True)
def command(args,timeout=60):
    return subprocess.run(args,capture_output=True,text=True,timeout=timeout)
def confirmed_staging_loss(result):
    if result.returncode:
        return 'NOT_FOUND:' in result.stderr
    return preempted(json.loads(result.stdout))

def stop_observer():
    p=command(['systemctl','--user','stop','geo3k-parity-20260919-controller.service'])
    if p.returncode not in (0,5):p.check_returncode()
def ready_nodes():
    nodes={}
    for zone in REGIONS:
        p=command(['gcloud','compute','tpus','tpu-vm','list','--project=vision-mix','--zone='+zone,'--format=json']);p.check_returncode()
        nodes.update({d['name'].split('/')[-1]:d for d in json.loads(p.stdout) if d.get('state')=='READY' and d.get('health')=='HEALTHY' and d.get('acceleratorType')=='v6e-32' and len(d.get('networkEndpoints',[]))==8 and 'rebecca' in d['name'].split('/')[-1].lower()})
    return nodes
def probe(node):
    code="from pathlib import Path;import subprocess,json;d=[str(p) for p in Path('/dev/vfio').glob('[0-9]*')];r=subprocess.run(['sudo','-n','fuser',*d],capture_output=True,text=True,timeout=10);print(json.dumps({'devices':len(d),'idle':len(d)==4 and r.returncode==1 and not r.stdout.strip() and not r.stderr.strip()}))"
    def one(e):
        p=command(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','StrictHostKeyChecking=accept-new','-i',KEY,'rebecca@'+e['accessConfig']['externalIp'],'python3 -c '+shlex.quote(code)],25)
        return json.loads(p.stdout).get('idle') is True if p.returncode==0 else False
    with concurrent.futures.ThreadPoolExecutor(8) as pool:return list(pool.map(one,node['networkEndpoints']))
def transfer(control,files):
    with tarfile.open(R/'continuation-launch.tar.gz','w:gz') as tar:
        for f in files:tar.add(R/f,arcname=f)
    credential=netrc.netrc().authenticators('api.wandb.ai')[2]
    def one(i):
        p=command(['scp','-q','-o','BatchMode=yes',*control.ssh_options(i),'-i',KEY,str(R/'continuation-launch.tar.gz'),'rebecca@'+control.hosts()[i]+':'+str(R)+'/continuation-launch.tar.gz'])
        if p.returncode:raise RuntimeError(f'Launch bundle transfer failed on worker {i}: {p.stderr[-1600:]}')
        control.ssh(i,f'cd {R} && tar -xzf continuation-launch.tar.gz --no-same-owner --no-same-permissions',30).check_returncode()
        p=subprocess.run(['ssh','-o','BatchMode=yes',*control.ssh_options(i),'-i',KEY,'rebecca@'+control.hosts()[i],f'umask 077; mkdir -p {R}/.auth; cat >{R}/.auth/wandb'],input=credential,capture_output=True,text=True,timeout=30);p.check_returncode()
    with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(one,range(8)))
def run_script(name,timeout):
    p=command([PYTHON,str(R/name)],timeout)
    (R/(name+'.continuation.log')).write_text(p.stdout+'\n'+p.stderr)
    if p.returncode:raise RuntimeError(f'{name} failed; inspect {name}.continuation.log before retrying')
def relocate(resource,node):
    from staging_reservations import reservations
    owner=reservations().get(node['name'].split('/')[-1])
    if owner and owner!=EXPERIMENT:return
    db=Database();store=ExternalRuns(db)
    assert not any(r['state'] in {'RUNNING','LAUNCHING','UNKNOWN'} for r in store.rows(EXPERIMENT))
    receipt=json.loads((R/'latest-durable.json').read_text());step=receipt['step'];assert step>=16 and receipt['region'] in {'us-east5','europe-west4','us-central1'}
    zone=node['name'].split('/')[3];bucket=REGIONS[zone]
    hf=None
    if receipt['region']!=zone.rsplit('-',1)[0]:
        hf=json.loads((R/'hf-recovery.json').read_text()) if (R/'hf-recovery.json').exists() else None
        if not hf or hf['step']!=step or hf['sha256']!=receipt['sha256']:
            status('pending-hf-publication',resume_step=step,source_region=receipt['region'],destination_zone=zone);return
    name=node['name'].split('/')[-1];rid=resource['id']
    # Stop only the local observer; no remote process is stopped.
    stop_observer()
    budget=json.loads((R/'controller-state.json').read_text())
    if not retry_permitted(budget,node):write(R/'controller-state.json',budget);return
    write(R/'controller-state.json',budget)
    status('staging',tpu=name,resource=rid,resume_step=step)
    p=R/'control.py';s=p.read_text();s='\n'.join('TPU='+repr(name) if line.startswith('TPU=') else 'RESOURCE='+repr(rid) if line.startswith('RESOURCE=') else 'ZONE='+repr(zone) if line.startswith('ZONE=') else line for line in s.splitlines())+'\n';p.write_text(s)
    write(R/'cloud.json',node)
    p=R/'config.yaml';config=yaml.safe_load(p.read_text());config['checkpoint'].update(resume_from=str(R/'shared/checkpoints'),resume_step=step);p.write_text(yaml.safe_dump(config,sort_keys=False))
    p=R/'protocol.json';raw=p.read_bytes();previous=hashlib.sha256(raw).hexdigest();(R/f'protocol-{previous}.json').write_bytes(raw);protocol=json.loads(raw);protocol['recovery']['bucket']=bucket;protocol['recovery_patch']['resume_optimizer_step']=step;protocol['recovery_patch']['previous_manifest_sha256']=previous;protocol['file_sha256']['config.yaml']=hashlib.sha256((R/'config.yaml').read_bytes()).hexdigest();write(p,protocol);(R/'protocol.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'\n')
    task=json.loads((R/'current-task.json').read_text());task['restart_request'].update(phase='staging',resume_optimizer_step=step,tpu=name,resource_id=rid);task['active_manifest_sha256']=(R/'protocol.sha256').read_text().strip();write(R/'current-task.json',task)
    from jobman.board_assignments import request_lock
    with request_lock(db.root):
        assert not any(x['resource_id']==rid and x['state'] in {'RUNNING','LAUNCHING','UNKNOWN'} for x in store.rows()), 'Target has active ownership'
        p=default_registry_path(db);registry=yaml.safe_load(p.read_text())
        for e in registry['experiments']:
            if e['id']==EXPERIMENT:e['assigned_resource_ids']=[rid]
            elif rid in e.get('assigned_resource_ids',[]):e['assigned_resource_ids'].remove(rid)
        BoardRegistry.model_validate(registry);tmp=p.with_suffix('.tmp');tmp.write_text(yaml.safe_dump(registry,sort_keys=False));tmp.replace(p)
    import control
    control=importlib.reload(control);control.cloud();control.idle()
    run_script('stage.py',240)
    transfer(control,['entry.py','worker.py','launch_worker.sh','protocol.json','protocol.sha256','current-task.json','config.yaml','hf_bridge.py']+(['hf-recovery.json'] if hf else []))
    # A freshly booted TPU VM runs Ubuntu's own apt-daily in the background. Wait for
    # it to release the apt/dpkg locks, and give `apt-get update` a lock timeout too:
    # the install alone had one, so a single worker racing apt-daily blocked recovery.
    apt=('for i in $(seq 90); do sudo -n fuser /var/lib/apt/lists/lock /var/lib/dpkg/lock /var/lib/dpkg/lock-frontend >/dev/null 2>&1 || break; sleep 5; done; '
         'sudo -n apt-get -o DPkg::Lock::Timeout=300 -qq update && sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 install -y -qq nfs-common nfs-kernel-server')
    results=control.parallel('if test -x /sbin/mount.nfs && test -x /usr/sbin/exportfs; then true; else '+apt+'; fi',900)
    write(R/'nfs-package-results.json',{'at':__import__('time').time(),'workers':[{'worker':i,'rc':p.returncode,'stdout':p.stdout[-1500:],'stderr':p.stderr[-1500:]} for i,p in enumerate(results)]})
    assert all(p.returncode==0 for p in results),'NFS package setup failed'
    for _ in range(30):
        results=control.parallel(f'test -s {R}/prepared.json',30)
        if all(p.returncode==0 for p in results):break
        time.sleep(30)
    else:raise RuntimeError('Environment preparation incomplete; inspect prepare.log on workers')
    run_script('setup_temporary_storage.py',240)
    status('restoring',tpu=name,resume_step=step)
    target=f'{R}/shared/checkpoints/{step}/_CHECKPOINT_METADATA'
    existing=control.ssh(0,f'test -s {target}',30)
    if existing.returncode==0:
        check=control.ssh(0,'python3 -c '+shlex.quote("import json;from pathlib import Path;m=json.loads(Path("+repr(target)+").read_text());assert m['commit_timestamp_nsecs']=="+repr(receipt['checkpoint_commit_timestamp_nsecs'])),30);check.check_returncode()
    else:
        restore=(f'{R}/venv/bin/python -u {R}/hf_bridge.py restore {R}/hf-recovery.json --directory {R}/shared/checkpoints' if hf else f'{R}/venv/bin/python -u {R}/checkpoint_archive.py restore --directory {R}/shared/checkpoints --bucket {receipt["bucket"]} --prefix {EXPERIMENT} --step {step}')
        control.ssh(0,f'nohup {restore} >{R}/restore-{step}.log 2>&1 </dev/null &',30).check_returncode()
        for _ in range(30):
            p=control.ssh(0,f'tail -8 {R}/restore-{step}.log',30);p.check_returncode()
            lines=[x for x in p.stdout.splitlines() if x.startswith(('DURABLE_CHECKPOINT=','HF_RECOVERY='))]
            if lines:
                actual=json.loads(lines[-1].split('=',1)[1]);assert actual['sha256']==receipt['sha256'];break
            if 'Error' in p.stdout or 'Traceback' in p.stdout:raise RuntimeError('Checkpoint restore failed: '+p.stdout[-600:])
            time.sleep(30)
        else:raise RuntimeError('Checkpoint restore deadline exceeded; retain staging and inspect restore log')
    assert all(p.returncode==0 for p in control.parallel(f'test -s {target}',30))
    control.ssh(0,'python3 -c '+shlex.quote("from pathlib import Path;Path("+repr(str(R/'shared/latest-durable.json'))+").write_text("+repr(json.dumps(receipt))+")"),30).check_returncode()
    control.cloud();control.idle()
    claim=store.claim(EXPERIMENT,'seed0-20batches',rid,expected_tpu_name=name);write(R/'claim.json',claim);(R/'claim.json').chmod(0o600)
    s=json.loads((R/'controller-state.json').read_text());s.update(phase='restoring',resume_step=step,optimizer_step=step,durable_checkpoint=receipt,restart_attempt=claim['run_id'],workers=[]);s.pop('blocker',None);s.pop('controller_error',None);write(R/'controller-state.json',s)
    import launch
    importlib.reload(launch).launch()
    subprocess.run(['systemctl','--user','reset-failed','geo3k-parity-20260919-controller.service'],capture_output=True,text=True)
    subprocess.run(['systemctl','--user','start','geo3k-parity-20260919-controller.service'],check=True,capture_output=True,text=True)
    status('launched',tpu=name,resume_step=step,attempt_id=claim['run_id'])
    task=json.loads((R/'current-task.json').read_text());task['restart_request'].update(phase='launched',attempt_id=claim['run_id']);write(R/'current-task.json',task)

def tick():
    db=Database();store=ExternalRuns(db)
    if db.experiment_states()[EXPERIMENT]['lifecycle']!='ACTIVE':return False
    task=json.loads((R/'current-task.json').read_text())
    if not task.get('idle_continuation',{}).get('enabled',False):return False
    s=json.loads((R/'controller-state.json').read_text())
    runs=store.rows(EXPERIMENT);active=[r for r in runs if r['state'] in {'RUNNING','LAUNCHING','UNKNOWN'}]
    if active:
        # A live/unverified placement is never duplicated. Exact NOT_FOUND can fence loss.
        old=active[-1];p=command(['gcloud','compute','tpus','tpu-vm','describe',old['tpu_name'],'--project=vision-mix','--zone='+old['zone'],'--format=json'])
        if p.returncode==0 and preempted(json.loads(p.stdout)):
            evidence={'capacity_recovery':{'vm_state':'PREEMPTED','observed_at':time.time(),'tpu_name':old['tpu_name']}}
            observe_absence(store,old,json.dumps(evidence))
        if p.returncode and 'NOT_FOUND:' in p.stderr:observe_absence(store,old,'Idle continuation adapter: exact previous TPU NOT_FOUND; no SSH inference.')
        return True
    old=runs[-1] if runs else None
    if old and old['state']=='LOST' and old['run_id'] not in s.setdefault('counted_failures',[]):
        stop_observer()
        count_loss(s,old['run_id'],old);s['phase']='pending-capacity';s['blocker']='Waiting for existing healthy idle v6e-32 in checkpoint region';write(R/'controller-state.json',s)
    discovered={}
    if task.get('idle_continuation',{}).get('name_based_discovery'):
        sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
        from rebecca_capacity import scan
        fleet=scan(max_age=60,register=True)
        discovered={r['node']['name'].split('/')[-1]:r for r in fleet['nodes']}
        nodes={n:r['node'] for n,r in discovered.items() if r['verified_idle'] and r['node']['name'].split('/')[3] in REGIONS}
    else:nodes=ready_nodes()
    busy=[]
    # Existing registered capacity, including inventoried tpuswarm slices; every worker must be idle.
    with db.connect() as c:
        resources=[dict(r) for r in c.execute('SELECT r.*,q.config_json FROM resources r JOIN queues q ON q.name=r.queue_name').fetchall()]
    registered={r['tpu_name']:r for r in resources if json.loads(r['config_json'])['tpu'].get('zone') in REGIONS and not r['queue_name'].startswith('geo3k-existing-')}
    preferred=task.get('idle_continuation',{}).get('preferred_tpu')
    for name,node in sorted(nodes.items(),key=lambda item:item[0]!=preferred):
        if name not in registered:continue
        occupied={r['resource_id'] for r in store.rows() if r['state'] in {'RUNNING','LAUNCHING','UNKNOWN'}}
        if registered[name]['id'] in occupied:continue
        evidence=[w.get('idle',False) for w in discovered[name]['workers']] if name in discovered else probe(node);busy.append(dict(tpu=name,idle_workers=sum(evidence),workers=8))
        if all(evidence):
            resource=registered.get(name)
            if resource is None:
                # Bookkeeping only: never start this queue or provision a resource.
                from jobman.config import QueueConfig
                q=yaml.safe_load((R/'existing-capacity.queue.yaml').read_text())
                qname='geo3k-existing-'+hashlib.sha256(name.encode()).hexdigest()[:12]
                q.update(name=qname,capacity=1,resource_name_prefix=qname)
                cfg=QueueConfig.model_validate(q);payload=cfg.model_dump_json()
                path=R/(qname+'.queue.yaml');path.write_text(yaml.safe_dump(q,sort_keys=False))
                db.register_queue(name=qname,config_path=str(path),config_json=payload,config_hash=hashlib.sha256(payload.encode()).hexdigest())
                db.mark_queue(qname,'STOPPED');db.ensure_resources(qname,1,user='rebecca',resource_name_prefix=qname)
                rid=qname+':0';db.replace_absent_resource_identity(rid,name)
                resource={'id':rid,'tpu_name':name}
            try:relocate(resource,node)
            except Exception as exc:
                if isinstance(exc,AssertionError) and str(exc)=='Target has active ownership':
                    status('pending-capacity',reason='Target claimed during staging; preserve its active workload and try another slice',tpu=name);continue
                p=command(['gcloud','compute','tpus','tpu-vm','describe',name,'--project=vision-mix','--zone='+node['name'].split('/')[3],'--format=json'])
                if confirmed_staging_loss(p):
                    st=json.loads((R/'controller-state.json').read_text());st.setdefault('staging_preemptions',[]).append({'tpu':name,'at':time.time(),'vm_state':'NOT_FOUND' if p.returncode else 'PREEMPTED'});st['phase']='pending-capacity';st.pop('blocker',None);write(R/'controller-state.json',st)
                    status('pending-capacity',reason='Confirmed staging preemption excluded from failure budget',tpu=name);return True
                if not isinstance(exc,AssertionError):raise

                if 'Not all workers verified idle' not in str(exc):raise
                status('pending-capacity',reason='Candidate became busy during preparation; retained staging; no workload launched',resume_step=16)
            return True
    status('pending-capacity',resume_step=json.loads((R/'latest-durable.json').read_text())['step'],checked=busy)
    return True

def main():
    with (R/'idle-continuation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        errors=0
        while True:
            try:
                if not tick():break
                errors=0
            except Exception as exc:
                # A recorded failure never stops recovery by itself (AGENTS.md). Keep the
                # diagnosis and retained staging, and retry with backoff instead of exiting;
                # exiting here left the adapter dead with nothing to restart it.
                errors+=1;wait=min(300*2**(errors-1),3600)
                status('retrying-after-error',reason=str(exc)[:1500],consecutive_errors=errors,retry_in_seconds=wait,
                       action='Automatic retry with backoff; retained staging is preserved')
                time.sleep(wait);continue
            time.sleep(300)
if __name__=='__main__':main()
