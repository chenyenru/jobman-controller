"""Isolated retry workers and terminal cleanup, supervised by one systemd unit."""
import copy, fcntl, hashlib, json, multiprocessing, re, time, requests, uuid
from recover_v6e32 import ROOT, atomic, Recovery
from jobman.board_assignments import request_lock

CTX=multiprocessing.get_context('fork')

def key(r):return hashlib.sha256(r['id'].encode()).hexdigest()[:20]
def status_path(r):return ROOT/('retry-status-'+key(r)+'.json')
def cleanup_path(x):return ROOT/('cleanup-'+x['label']+'.json')

def quota_cooldown(seconds=90):
    with (ROOT/'recovery-api-pacing.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=ROOT/'recovery-api-cooldown.json'
        old=json.loads(path.read_text()) if path.exists() else {}
        atomic(path,{'until':max(old.get('until',0),time.time()+seconds)})

def pace_api():
    # Reserve at most 120 calls/minute across all recovery processes. Never
    # clamp a backlog: clamping collapses reservations into simultaneous calls.
    with (ROOT/'recovery-api-pacing.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        # Wall-clock time: a persisted monotonic value is meaningless after a
        # reboot and once stalled every worker for ~20 days (2026-10-03).
        lock.seek(0);value=lock.read().strip();now=time.time()
        try:reserved=float(value)
        except ValueError:reserved=now
        if reserved>now+600:reserved=now  # stale or foreign-clock reservation
        path=ROOT/'recovery-api-cooldown.json'
        cooldown=json.loads(path.read_text()).get('until',0) if path.exists() else 0
        due=max(now,reserved,cooldown)
        lock.seek(0);lock.truncate();lock.write(str(due+0.5));lock.flush()
    time.sleep(max(0,due-time.time()))

# A zone's resource quota (cores) is not an API rate limit: it frees when anyone
# deletes a queued resource, so it is retried per slot without pausing the fleet.
QUOTA_RETRY_SECONDS=90
QUOTA_RETRY_OVERRIDES={'east5-v5p64-extra-20260915:0':15}

def resource_quota(error):
    m=re.search(r"Quota limit '([^']+)' has been exceeded",str(error or ''))
    return m.group(1) if m and str(error).startswith('429:') and 'request' not in m.group(1).lower() else None

def retry_interval(result,resource_id=None):
    if result.get('action')=='blocked':
        if resource_quota(result.get('error')):return QUOTA_RETRY_OVERRIDES.get(resource_id,QUOTA_RETRY_SECONDS)
        return 2
    return 30 if result.get('action') in {'monitor','replacement-waiting'} else 2

def save_slots(c):
    with (ROOT/'recovery-journal-write.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        data=json.loads(c.state_path.read_text()) if c.state_path.exists() else {}
        for r in c.resources:
            if r['id'] in c.state:data[r['id']]=c.state[r['id']]
        atomic(c.state_path,data)

# Cloud evidence read before the board assignment lock must still be this
# recent when it is acted on under the lock; otherwise it is read again.
EVIDENCE_MAX_AGE=60
CLEANUP_BLOCKED_SECONDS=30

def cleanup_step(c,r,x,state):
    from replacement_recovery import contract, TERMINAL, deletable
    path=cleanup_path(x)
    if state.get('operation'):
        op=c.api('GET',state['operation'])
        if op is None:raise RuntimeError('Cleanup operation inaccessible')
        if not op.get('done'):return
        if op.get('error'):
            state.pop('operation');atomic(path,state)
            raise RuntimeError('Cleanup operation failed: '+str(op['error']))
        state.pop('operation');atomic(path,state)
    # Paced cloud reads and supervisor restarts never run under the board
    # assignment lock: it only re-fences locally around one pre-paced DELETE.
    c.guard(r)
    if c.db.resource(r['id'])['generation']!=x['generation']:raise RuntimeError('Cleanup generation changed')
    parent='projects/vision-mix/locations/'+r['tpu']['zone']
    qrpath=parent+'/queuedResources/'+x['old'];nodepath=parent+'/nodes/'+x['old']
    qr=c.api('GET',qrpath);contract(qr,x['old'],r)
    node=c.api('GET',nodepath)
    if qr and qr.get('state',{}).get('state') not in TERMINAL:raise RuntimeError('Original is not terminal')
    if node and (not qr or not deletable(node,qr)):raise RuntimeError('Original VM is not conclusively terminal')
    if not qr and not node:
        state.update(done=True,completed_at=time.time());atomic(path,state);return
    observed=time.monotonic()
    c.reserve_api()
    with request_lock(c.db.root):
        if time.monotonic()-observed>EVIDENCE_MAX_AGE:raise RuntimeError('Cloud evidence expired waiting for the board lock; re-reading')
        c.guard(r,restart=False)
        current=c.db.resource(r['id'])
        if current['generation']!=x['generation']:raise RuntimeError('Cleanup generation changed')
        state.update(intent='delete-vm' if node else 'delete-request',at=time.time());atomic(path,state)
        params={} if node else {'force':'false','requestId':str(uuid.uuid5(uuid.NAMESPACE_URL,qrpath+'/concurrent-cleanup'))}
        op=c.api_reserved('DELETE',nodepath if node else qrpath,params=params)
        if op:state['operation']=op['name']
        atomic(path,state)

def original_key(x):
    # Candidate retries within a generation change only new/label; every one
    # of them cleans the same original, so a single worker serves them all.
    return hashlib.sha256((x['old']+'\0'+str(x['generation'])).encode()).hexdigest()[:20]

def cleanup_labels(x):
    prefix=x['old'][:39]+'-r'
    return [x['label']]+[n[len(prefix):] for n in x.get('failed_names',[]) if n.startswith(prefix)]

def cleanup_worker(c,r,x):
    c.session=requests.Session();c.token_deadline=0
    with (ROOT/('cleanup-original-'+original_key(x)+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=cleanup_path(x);state=json.loads(path.read_text()) if path.exists() else {}
        while not state.get('done'):
            blocked=False
            try:cleanup_step(c,r,x,state)
            except Exception as ex:
                blocked=True;state.update(error=str(ex),checked_at=time.time());atomic(path,state)
            if not state.get('done'):time.sleep(CLEANUP_BLOCKED_SECONDS if blocked else 2)

def ensure_cleanup(c,r,x):
    if r['id'] not in getattr(c,'concurrent_enabled',set()):return False
    # Submission has actually been attempted, including a quota-rejected POST.
    if not x.get('submission_attempted_at'):return False
    # Reap exited workers first: a done cleanup returns below without a join,
    # which left one zombie per replacement generation for the worker's life.
    workers=c.__dict__.setdefault('_cleanup_workers',{})
    for k,p in list(workers.items()):
        if not p.is_alive():p.join();del workers[k]
    for label in cleanup_labels(x):
        path=ROOT/('cleanup-'+label+'.json')
        if path.exists() and json.loads(path.read_text()).get('done'):
            if not x.get('original_released'):x['original_released']=True;c.save()
            return True
    if original_key(x) not in workers:
        process=CTX.Process(target=cleanup_worker,args=(c,copy.deepcopy(r),copy.deepcopy(x)),daemon=True)
        process.start();workers[original_key(x)]=process
    return False

def retry_worker(c,r):
    c.resources=[r];c.session=requests.Session();c.token_deadline=0
    c.state=json.loads(c.state_path.read_text())
    # Parent arguments may predate a completed handoff when a worker restarts.
    current=c.db.resource(r['id'])
    manifest=json.loads((ROOT/'all-ongoing-recovery-targets.json').read_text())
    target=manifest['targets'][r['id']]['name']
    pending=c.state.get(r['id'],{}).get('replacement',{})
    if current['tpu_name']!=target and current['tpu_name']!=pending.get('new'):
        raise RuntimeError('Restart identity differs from enrollment and handoff journal')
    r['tpu_name']=current['tpu_name']
    previous=None
    while True:
        start=time.monotonic()
        try:result=c.tick(r)
        except Exception as ex:result={'action':'blocked','error':str(ex)}
        now=time.time();interval=retry_interval(result,r['id'])
        atomic(status_path(r),{'checked_at':now,'retry_interval_seconds':interval,'next_check_seconds':interval,'resource':r['id'],**result})
        if result!=previous:print(json.dumps({'resource':r['id'],'at':now,**result}),flush=True)
        previous=result
        # No overlapping submissions; slow cloud calls can exceed the cadence.
        time.sleep(max(0,interval-(time.monotonic()-start)))

def ordinary_worker(c,resources):
    c.resources=resources;c.STATUS_FILE='recover-ordinary-status.json'
    c.state=json.loads(c.state_path.read_text());c.session=requests.Session();c.token_deadline=0
    Recovery.run(c)

def supervise(c):
    resources=c.resources
    specs=[(retry_worker,(c,r)) for r in resources if r['id'] in c.concurrent_enabled]
    ordinary=[r for r in resources if r['id'] not in c.concurrent_enabled]
    if ordinary:specs.append((ordinary_worker,(c,ordinary)))
    workers={}
    while True:
        for i,(target,args) in enumerate(specs):
            if i not in workers or not workers[i].is_alive():
                if i in workers:workers[i].join()
                process=CTX.Process(target=target,args=args);process.start();workers[i]=process
        # A status snapshot failure (e.g. ENOSPC, or a worker's half-written file) must never stop this
        # loop: it is what respawns dead workers. 2026-10-23 03:34 a full disk killed it and recovery halted.
        try:
            results={};p=ROOT/'recover-ordinary-status.json'
            if ordinary and p.exists():results.update(json.loads(p.read_text()).get('resources',{}))
            for r in resources:
                if r['id'] in c.concurrent_enabled and status_path(r).exists():results[r['id']]=json.loads(status_path(r).read_text())
            atomic(ROOT/c.STATUS_FILE,{'status':'running','checked_at':time.time(),'controller':{'code_sha':getattr(c,'code_sha',None)},'target':len(resources),'resources':results,'concurrent_retry_interval_seconds':2})
        except (OSError,ValueError) as e:
            print(json.dumps({'at':time.time(),'action':'status-write-failed','error':repr(e)[:300]}),flush=True)
        time.sleep(2)
