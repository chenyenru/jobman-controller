"""Stage sources for an existing recovery claim without overwriting prior attempts.

Requires fresh exact-node idle evidence and a pinned full-state manifest. Does
not allocate, move assignments, upload credentials, install, or dispatch.
"""
import argparse,fcntl,json,math,time
from pathlib import Path
from replacement_transport import for_claim
from replacement_manifest import validate
from replacement_staging import stage_sources
from stage_replacement import save
R=Path(__file__).resolve().parent

def check(binding,evidence,receipt,raw,protocol_hash,now):
    validate(raw,receipt,protocol_hash)
    if (evidence.get('identity')!=binding['identity'] or str(evidence.get('cloud_node_id'))!=binding['node_id']
        or evidence.get('resource_id')!=binding['resource_id'] or evidence.get('physical_identity_rechecked') is not True
        or evidence.get('verified_idle') is not True):raise ValueError('Exact replacement idle identity not verified')
    workers=evidence.get('workers',[])
    if len(workers)!=1 or workers[0].get('index')!=0:raise ValueError('Expected exactly one worker')
    worker=workers[0];stamp=worker.get('observed_at')
    if (worker.get('device_idle') is not True or worker.get('error') or not worker.get('boot_id')
        or type(stamp) not in (int,float) or not math.isfinite(stamp) or not 0<=now-stamp<=60):raise ValueError('Worker idle evidence absent or expired')
    return dict(run_id=binding['run_id'],identity=binding['identity'],node_id=binding['node_id'],
                resource_id=binding['resource_id'],cloud_create_time=binding['created_at'],boot_id=worker['boot_id'],
                checkpoint=receipt,phase='RECOVERY_SOURCE_STAGING',training_dispatched=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for option in ('run-id','idle-evidence','checkpoint-receipt','manifest'):p.add_argument('--'+option,required=True)
    p.add_argument('--stage-bootstrap-request',action='store_true',help='Stage the step12 bootstrap receipt after sources; never dispatch')
    args=p.parse_args();t=for_claim(args.run_id)
    evidence=json.loads(Path(args.idle_evidence).read_text());receipt=json.loads(Path(args.checkpoint_receipt).read_text());raw=Path(args.manifest).read_bytes()
    protocol_hash=json.loads((R/'protocol.json').read_text())['protocol_hash']
    attempt=check(t.binding,evidence,receipt,raw,protocol_hash,time.time())
    directory=R/'recovery-attempts';directory.mkdir(exist_ok=True);path=directory/f'{args.run_id}.json'
    with (directory/f'{args.run_id}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if path.exists():
            previous=json.loads(path.read_text())
            for key in ('run_id','identity','node_id','boot_id','checkpoint','cloud_create_time'):
                if previous.get(key)!=attempt[key]:raise ValueError('Existing recovery attempt differs')
            if previous.get('training_dispatched'):raise ValueError('Inspect existing training before staging')
        if t.check_current()!=t.binding:raise ValueError('Claim changed')
        save(path,dict(attempt,at=time.time()))
        try:staged=stage_sources(t,R/'replacement-staging/latest.json')
        except Exception as exc:
            save(path,dict(attempt,at=time.time(),phase='SOURCE_STAGING_FAILED',error=type(exc).__name__));raise
        save(path,dict(attempt,at=time.time(),phase=staged['state'],source_staging=staged))
        if args.stage_bootstrap_request:
            from replacement_recovery_request import stage
            completed=dict(attempt,phase=staged['state'],source_staging=staged)
            response=stage(t,completed,raw,protocol_hash)
            save(path,dict(completed,at=time.time(),bootstrap_request=response))
    print(json.dumps({'run_id':args.run_id,'state':staged['state'],'attempt_path':str(path)}))
if __name__=='__main__':main()
