"""One bounded staged retry using the existing exclusive v6e8 claim."""
import fcntl,hashlib,json,os,shlex,subprocess,time
import launch_europe_v6e8_guarded as x
OLD_JOB='gemma4-base-grpo-v6e8-staged-west4-20260917-r3'
OLD_RECEIPT=x.ROOT/(OLD_JOB+'-launch.json')
x.JOB='gemma4-base-grpo-v6e8-staged-west4-20260917-r4'
x.OUTPUT='gs://rebecca_europe_west4/afterpretraining/grpo-gsm8k/smoke/'+x.JOB
x.RECEIPT=x.ROOT/(x.JOB+'-launch.json');x.STATUS=x.ROOT/(x.JOB+'-controller.json')
AUDIT=x.ROOT/'staged-smoke-20260917'
x.NAMES=(*x.NAMES,'gemma-staged-protocol.json','gemma_serial_residency.py')
os.environ['GEMMA_STAGED_SMOKE']='1'


def main():
    db=x.Database();store=x.ExternalRuns(db)
    with (db.root/(x.JOB+'.controller.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        proof=json.loads((AUDIT/'validation.json').read_text())
        for name,digest in proof['source_sha256'].items():
            if hashlib.sha256((x.ROOT/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Validated staged source changed: '+name)
        receipt=json.loads(x.RECEIPT.read_text()) if x.RECEIPT.exists() else None
        if receipt and receipt['phase'] in ('DISPATCHING','DISPATCHED'):
            x.status('INSPECT_EXISTING_ATTEMPT',run_id=receipt['run_id']);return
        if receipt is None:
            old=json.loads(OLD_RECEIPT.read_text());x.current(store,old)
            code="import json,pathlib; print(pathlib.Path("+repr(str(x.ROOT/(OLD_JOB+'.worker-0.status.json')))+").read_text())"
            status=json.loads(x.ssh('python3 -c '+shlex.quote(code)))
            if status.get('run_id')!=old['run_id'] or status.get('state')!='FAILED' or status.get('exit_code')!=1:
                raise RuntimeError('Prior attempt is not conclusively failed')
            evidence=x.verify();x.current(store,old)
            receipt=dict(old,job_id=x.JOB,phase='CLAIMED',parent_job=OLD_JOB,
                         previous_failure=status,idle_evidence=evidence,created_at=time.time())
            x.write(x.RECEIPT,receipt)
        row=x.current(store,receipt)
        store.observe(row['claim_token'],'UNKNOWN',detail=x.detail('staging-staged-diagnostic'))
        x.status('STAGING',run_id=receipt['run_id'])
        if receipt['phase']!='STAGED':
            # Reuse verified installed artifacts/credentials; only stage changed Python/shell payloads.
            names=[n for n in x.NAMES if n.endswith(('.py','.sh','.json'))]
            args=['gcloud','compute','tpus','tpu-vm','scp',*[str(x.ROOT/n) for n in names],x.TPU+':'+str(x.ROOT)+'/',
                  '--project=vision-mix','--zone='+x.ZONE,'--worker=0','--scp-flag=-oBatchMode=yes','--scp-flag=-oStrictHostKeyChecking=yes']
            x.command(args,600)
            checks=['set -eu']
            for name in x.NAMES:
                checks.append('test "$(sha256sum '+shlex.quote(str(x.ROOT/name))+" | cut -d' ' -f1)\" = "+proof['source_sha256'][name])
            checks.append('test -s /home/rebecca/.netrc')
            x.ssh('bash -lc '+shlex.quote('; '.join(checks)),300)
            receipt['phase']='STAGED';x.write(x.RECEIPT,receipt)
        x.dispatch(store,receipt)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        x.status('BLOCKED',error=type(exc).__name__+': '+('bounded transport failed' if isinstance(exc,subprocess.CalledProcessError) else str(exc)))
        raise
