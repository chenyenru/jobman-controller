from control import *
import time
from jobman.database import Database
from jobman.external import ExternalRuns

def launch():
    info=cloud();idle()
    claim=json.loads((ROOT/'claim.json').read_text())
    runs=ExternalRuns(Database()).rows(EXPERIMENT)
    assert len([r for r in runs if r['state'] in {'LAUNCHING','RUNNING','UNKNOWN'}])==1
    assert claim['run_id']==runs[-1]['run_id']
    checks=parallel(f'test -s {ROOT}/prepared.json && test -s {ROOT}/shared/worker-7.ready && test -f {ROOT}/entry.py')
    assert all(r.returncode==0 for r in checks),'Staging incomplete'
    deadline=int(time.time())+300;server=info['networkEndpoints'][0]['ipAddress']
    results=parallel(lambda i:f'nohup bash {ROOT}/launch_worker.sh {i} {server} {claim["run_id"]} {deadline} >{ROOT}/wrapper-{i}.log 2>&1 </dev/null &',timeout=45)
    (ROOT/'launch-receipt.json').write_text(json.dumps(dict(at=time.time(),tpu=TPU,results=[dict(worker=i,rc=r.returncode,stderr=r.stderr[-1000:]) for i,r in enumerate(results)])))
    Database().record_workload_heartbeat(EXPERIMENT,job_id=None,phase='process-started',completed_units=None,total_units=80,detail=json.dumps(dict(status_pattern=str(ROOT/'status/worker-{worker}.json'),log_pattern=str(ROOT/'logs/worker-{worker}.log'),manifest=str(ROOT/'protocol.json'))))
    print('Launched tracked wrappers on eight workers; optimizer progress not yet verified')
if __name__=='__main__':launch()
