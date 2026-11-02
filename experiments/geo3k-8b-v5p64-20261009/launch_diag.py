from control import *
import time
from jobman.database import Database
from jobman.external import ExternalRuns

def launch():
    info=cloud();idle()
    claim=json.loads((ROOT/'claim-diag4096.json').read_text())
    runs=ExternalRuns(Database()).rows(EXPERIMENT)
    assert len([r for r in runs if r['state'] in {'LAUNCHING','RUNNING','UNKNOWN'}])==1
    assert claim['run_id']==runs[-1]['run_id']
    sha=(ROOT/'protocol-diag4096.sha256').read_text().strip()
    checks=parallel(f'test -s {ROOT}/prepared.json && test -f {ROOT}/diag_entry.py && test "$(sha256sum {ROOT}/protocol-diag4096.json | cut -d" " -f1)" = {sha}')
    assert all(r.returncode==0 for r in checks),'Staging incomplete or manifest mismatch'
    deadline=int(time.time())+300;server=info['networkEndpoints'][0]['ipAddress']
    results=parallel(lambda i:f'nohup bash {ROOT}/launch_worker_diag.sh {i} {server} {claim["run_id"]} {deadline} >{ROOT}/diag-wrapper-{i}.log 2>&1 </dev/null &',timeout=45)
    (ROOT/'diag-launch-receipt.json').write_text(json.dumps(dict(at=time.time(),tpu=TPU,instance_id=info['id'],coordinator=server,results=[dict(worker=i,rc=r.returncode,stderr=r.stderr[-1000:]) for i,r in enumerate(results)])))
    assert all(r.returncode==0 for r in results)
    Database().record_workload_heartbeat(EXPERIMENT,job_id=None,phase='process-started',completed_units=0,total_units=207,detail=json.dumps(dict(status_pattern=str(ROOT/'status/diag-worker-{worker}.json'),log_pattern=str(ROOT/'logs/diag-worker-{worker}.log'),manifest=str(ROOT/'protocol-diag4096.json'))))
    print('Launched tracked diagnostic wrappers on eight workers')
if __name__=='__main__':launch()
