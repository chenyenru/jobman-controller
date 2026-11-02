"""Durable capacity replacement. Never starts workloads or deletes an active VM."""
import copy, fcntl, hashlib, json, os, time, uuid
from jobman.board_assignments import request_lock

TERMINAL = {'FAILED', 'SUSPENDED'}
DEAD = {'PREEMPTED', 'TERMINATED', 'STOPPED', 'SUSPENDED'}

def deletable(node, qr):
    # A DeleteNode that fails server-side (e.g. code 13, 2026-10-06) leaves the
    # node DELETING indefinitely. With its request terminal it runs no work, so
    # cleanup re-requests the deletion instead of waiting for a DEAD state.
    return node.get('state') in DEAD or (node.get('state') == 'DELETING' and bool(qr)
                                         and qr.get('state', {}).get('state') in TERMINAL)

def persist_target(controller, resource, name):
    from recover_v6e32 import ROOT, atomic
    with (ROOT/'recovery-targets-edit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path=ROOT/'all-ongoing-recovery-targets.json'
        data=json.loads(path.read_text()); target=data['targets'][resource['id']]
        replacement=controller.state[resource['id']]['replacement']
        if target['name'] not in {replacement['old'],name}:
            raise RuntimeError('Recovery enrollment identity changed')
        target['name']=name; data['updated_at']=time.time(); atomic(path,data)
    resource['tpu_name']=name

def contract(qr, name, resource, label=None):
    if not qr: return
    specs=qr.get('tpu',{}).get('nodeSpec',[])
    if len(specs)!=1: raise RuntimeError('Unexpected multi-node request')
    spec=specs[0];node=spec['node']
    if (spec.get('nodeId')!=name or node.get('acceleratorType')!=resource['tpu']['accelerator']
            or node.get('runtimeVersion')!=resource['tpu']['runtime_version'] or 'spot' not in qr):
        raise RuntimeError('Replacement cloud contract mismatch')
    if label and node.get('labels',{}).get('jobman-recovery')!=label:
        raise RuntimeError('Replacement provenance mismatch')

def tick(c,r,original=None):
    entry=c.state[r['id']]; x=entry.get('replacement')
    parent='projects/vision-mix/locations/'+r['tpu']['zone']
    if x is None:
        c.guard(r)
        contract(original,r['tpu_name'],r)
        if original is None or original['state']['state'] not in TERMINAL:
            raise RuntimeError('Original is not terminal')
        generation=c.db.resource(r['id'])['generation']
        label=hashlib.sha256((r['id']+r['tpu_name']+str(generation)).encode()).hexdigest()[:20]
        name=r['tpu_name'][:39]+'-r'+label
        node=original['tpu']['nodeSpec'][0]['node']
        config={k:copy.deepcopy(node[k]) for k in ('acceleratorType','runtimeVersion','networkConfig','serviceAccount','metadata','tags','labels','dataDisks','shieldedInstanceConfig') if k in node}
        config.setdefault('labels',{})['jobman-recovery']=label
        x=dict(old=r['tpu_name'],new=name,label=label,generation=generation,phase='requesting',node=config)
        entry['replacement']=x;c.save()
    oldqr=parent+'/queuedResources/'+x['old'];oldvm=parent+'/nodes/'+x['old']
    newqr=parent+'/queuedResources/'+x['new'];newvm=parent+'/nodes/'+x['new']
    current=c.db.resource(r['id'])
    if current['tpu_name'] not in {x['old'],x['new']}:
        raise RuntimeError('Slot identity no longer matches replacement journal')
    # Recover a crash between the DB transaction and target-manifest update.
    if current['tpu_name']==x['new']:
        persist_target(c,r,x['new']);x['phase']='cleanup';c.save()
    concurrent=r['id'] in c.__dict__.get('concurrent_enabled',set())
    cleanup_done=False
    if concurrent and x['phase']!='cleanup':
        from concurrent_recovery import ensure_cleanup
        cleanup_done=ensure_cleanup(c,r,x)
    if x.get('operation'):
        op=c.api('GET',x['operation'])
        if op is None:raise RuntimeError('Replacement operation inaccessible')
        if not op.get('done'):return {'action':'replacement-operation-pending','replacement':x['new']}
        if op.get('error'):
            x['last_error']=op['error'];x.pop('operation');c.save()
            return {'action':'replacement-operation-failed','error':x['last_error'],'replacement':x['new']}
        x.pop('operation');c.save()
    qr=c.api('GET',newqr);contract(qr,x['new'],r,x['label'])
    state=qr.get('state',{}).get('state') if qr else 'NOT_FOUND'
    if x['phase']=='cleanup' and state in TERMINAL|{'NOT_FOUND'}:
        # If the replacement itself fails during cleanup, preserve every prior
        # original and begin another replacement generation for the current slot.
        c.guard(r)
        node=c.api('GET',newvm)
        if node and node.get('state') not in DEAD:
            raise RuntimeError('Replacement loss is not conclusive')
        entry.setdefault('retired_originals',[]).append(x['old'])
        entry.setdefault('replacement_history',[]).append(copy.deepcopy(x))
        generation=current['generation']; old=x['new']
        label=hashlib.sha256((r['id']+old+str(generation)).encode()).hexdigest()[:20]
        node_config=copy.deepcopy(x['node']);node_config['labels']['jobman-recovery']=label
        entry['replacement']=dict(old=old,new=old[:39]+'-r'+label,label=label,generation=generation,phase='requesting',node=node_config)
        c.save()
        return {'action':'replacement-restart','replacement':entry['replacement']['new'],'original_preserved':not x.get('original_released',False)}
    if qr is None:
        if x['phase']=='cleanup':raise RuntimeError('Replacement disappeared after handoff; original retained')
        c.guard(r)
        if x.pop('failed_candidate',False):
            x.setdefault('failed_names',[]).append(x['new'])
            x['attempt']=x.get('attempt',0)+1
            label=hashlib.sha256((r['id']+x['old']+str(x['generation'])+'/'+str(x['attempt'])).encode()).hexdigest()[:20]
            x.update(new=x['old'][:39]+'-r'+label,label=label)
            x['node']['labels']['jobman-recovery']=label
            c.save()
            return {'action':'replacement-retry','replacement':x['new'],'original_preserved':not x.get('original_released',False)}
        # Once submissions start, the independent cleanup worker rechecks the
        # original; repeating its reads here would consume the shared API quota.
        if not (concurrent and x.get('submission_attempted_at')):
            old=c.api('GET',oldqr);contract(old,x['old'],r)
            if old and old.get('state',{}).get('state') not in TERMINAL:
                raise RuntimeError('Original changed; replacement creation paused')
            original_vm=c.api('GET',oldvm)
            deleting=False
            if concurrent and original_vm and original_vm.get('state')=='DELETING':
                from concurrent_recovery import cleanup_path
                path=cleanup_path(x)
                evidence=json.loads(path.read_text()) if path.exists() else {}
                deleting=evidence.get('intent')=='delete-vm'
            if original_vm and not deleting and (not old or original_vm.get('state') not in DEAD):
                raise RuntimeError('Original VM is not conclusively terminal')
        if c.api('GET',newvm) is not None:raise RuntimeError('Replacement VM exists without its queue')
        x['intent']='create';c.save()
        try:
            op=c.api('POST',parent+'/queuedResources',params={'queuedResourceId':x['new'],'requestId':str(uuid.uuid5(uuid.NAMESPACE_URL,newqr))},json={'spot':{},'tpu':{'nodeSpec':[{'parent':parent,'nodeId':x['new'],'node':x['node']}]}})
        finally:
            if concurrent:
                x['submission_attempted_at']=time.time();c.save()
                ensure_cleanup(c,r,x)
        x['operation']=op['name'];c.save()
        return {'action':'replacement-create','replacement':x['new'],'original_preserved':not x.get('original_released',False)}
    if state in TERMINAL and x['phase']!='cleanup':
        c.guard(r)
        with c.db.connect() as connection:
            if connection.execute('SELECT 1 FROM resources WHERE tpu_name=?',(x['new'],)).fetchone():
                raise RuntimeError('Failed candidate is registered elsewhere; cleanup paused')
        failed_vm=c.api('GET',newvm)
        if failed_vm and not deletable(failed_vm, qr):
            raise RuntimeError('Failed candidate VM may be live; preserved')
        x['failed_candidate']=True;x['intent']='delete-failed-candidate';c.save()
        path=newvm if failed_vm else newqr
        params={} if failed_vm else {'force':'false','requestId':str(uuid.uuid5(uuid.NAMESPACE_URL,newqr+'/failed-candidate'))}
        op=c.api('DELETE',path,params=params)
        if op:x['operation']=op['name']
        c.save()
        return {'action':'replacement-failed-cleanup','replacement':x['new'],'original_preserved':not x.get('original_released',False)}
    if state!='ACTIVE':
        return {'action':'replacement-waiting','replacement':x['new'],'cloud_state':state,'original_preserved':not x.get('original_released',False)}
    vm=c.api('GET',newvm)
    if not vm or vm.get('state')!='READY' or vm.get('acceleratorType')!=r['tpu']['accelerator']:
        return {'action':'replacement-readiness-check','replacement':x['new'],'original_preserved':not x.get('original_released',False)}
    if concurrent and x['phase']!='cleanup' and not cleanup_done:
        return {'action':'replacement-awaiting-concurrent-cleanup','replacement':x['new']}
    if x['phase']!='cleanup':
        # Paced cloud reads happen before the board assignment lock; under it
        # only recent evidence plus local identity/owner fencing gate the CAS.
        from concurrent_recovery import EVIDENCE_MAX_AGE
        c.guard(r)
        old=c.api('GET',oldqr);contract(old,x['old'],r)
        oldnode=c.api('GET',oldvm)
        if old and old.get('state',{}).get('state') not in TERMINAL:raise RuntimeError('Original is no longer terminal')
        if oldnode and oldnode.get('state') not in DEAD:raise RuntimeError('Original VM is not conclusively dead')
        observed=time.monotonic()
        with request_lock(c.db.root):
            if time.monotonic()-observed>EVIDENCE_MAX_AGE:raise RuntimeError('Cloud evidence expired waiting for the board lock; re-reading')
            c.guard(r,restart=False)
            x['phase']='handoff-intent';c.save()
            c.db.handoff_capacity_identity(r['id'],x['old'],x['new'],x['generation'])
            persist_target(c,r,x['new']);x['phase']='cleanup';c.save()
        return {'action':'replacement-handoff','replacement':x['new'],'original_preserved':not x.get('original_released',False)}
    # The old identity is no longer schedulable through this slot. Check current
    # replacement readiness on every cleanup pass; never delete active old VMs.
    if c.db.resource(r['id'])['tpu_name']!=x['new']:raise RuntimeError('Handoff not verified')
    cleanup_name=(entry.get('retired_originals') or [x['old']])[0]
    oldqr=parent+'/queuedResources/'+cleanup_name;oldvm=parent+'/nodes/'+cleanup_name
    old=c.api('GET',oldqr);contract(old,cleanup_name,r)
    if old and old.get('state',{}).get('state') not in TERMINAL:raise RuntimeError('Original request recovered; cleanup paused')
    node=c.api('GET',oldvm)
    if node:
        if not deletable(node, old):raise RuntimeError('Original VM is not terminal; cleanup paused')
        path=oldvm;action='delete-original-vm'
    elif old: path=oldqr;action='delete-original-request'
    else:
        if entry.get('retired_originals'):
            entry['retired_originals'].pop(0);c.save()
            return {'action':'replacement-ancestor-cleaned','replacement':r['tpu_name']}
        entry.setdefault('replacement_history',[]).append(copy.deepcopy(x));entry.pop('replacement');c.save()
        return {'action':'replacement-complete','replacement':r['tpu_name'],'cloud_state':'ACTIVE'}
    x['intent']=action;c.save()
    params={'force':'false','requestId':str(uuid.uuid5(uuid.NAMESPACE_URL,path+'/replacement-cleanup'))} if path==oldqr else {}
    op=c.api('DELETE',path,params=params)
    if op:x['operation']=op['name']
    c.save()
    return {'action':action,'replacement':x['new']}
