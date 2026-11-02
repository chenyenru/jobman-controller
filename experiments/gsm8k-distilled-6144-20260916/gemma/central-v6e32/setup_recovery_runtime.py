"""Stage pinned CPU runtime setup and dispatch once per worker on existing SFT claim."""
import sys,json,shlex,base64,hashlib,time,fcntl,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent;S=ROOT.parent
sys.path.insert(0,str(S))
import stage_bootstrap as stage
import start_bootstrap as start
from central_transport import for_claim,EXPERIMENT
sys.path.insert(0,'/home/rebecca/tpu-utilization-20260917')
from central_platform import source
REMOTE_ROOT=str(ROOT/'runtime-setup')
STAGE=stage.REMOTE.replace(str(S),REMOTE_ROOT).replace("'bootstrap_runtime.py','runtime-installed", "'setup_util.py','device_guard.py','bootstrap_runtime.py','runtime-installed")
START=start.REMOTE.replace(str(S),REMOTE_ROOT)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int,choices=range(8));args=parser.parse_args();selected=[args.worker] if args.worker is not None else list(range(8))
 with (ROOT/'runtime-setup-controller.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  claim=json.loads((ROOT/'claim.json').read_text());rid=claim['run_id']
  transports=[for_claim(rid,w) for w in range(8)]
  assert all(t.binding['node_id']==claim['node_id'] for t in transports)
  def idle(w):
   for attempt in range(3):
    result=json.loads(transports[w].ssh('sudo -n python3 -c '+shlex.quote(source())+' '+shlex.quote(json.dumps({'index':w,'family':'vfio','devices_expected':4,'capacity_script_sha256':[]})),timeout=90))
    if result.get('device_idle') or result.get('device_pids') or result.get('error_code')!='PROCESS_UNCLASSIFIED':return result
    if attempt<2:time.sleep(2)
   return result
  with ThreadPoolExecutor(max_workers=8) as pool:checks=list(pool.map(idle,selected))
  (ROOT/'runtime-setup-idle.json').write_text(json.dumps({'at':time.time(),'workers':checks},indent=2)+'\n')
  if not all(x.get('device_idle') is True and not x.get('error') for x in checks):raise ValueError('All-worker ownership/idleness required')
  def worker(w):
   t=transports[w];b=t.binding
   attempt=dict(experiment_id=EXPERIMENT,run_id=rid,resource_id=b['resource_id'],cloud_node_id=b['node_id'],cloud_create_time=b['created_at'],identity=b['identity'],restore_step=2)
   files=stage.inputs(attempt)
   for name in ['bootstrap_runtime.py','setup_util.py','device_guard.py']:files[name]=(ROOT/'runtime-setup'/name).read_bytes()
   t.ssh('mkdir -p '+shlex.quote(REMOTE_ROOT),timeout=30)
   receipts=[]
   for name,raw in files.items():
    sha=hashlib.sha256(raw).hexdigest();q=dict(name=name,payload=base64.b64encode(raw).decode(),sha256=sha)
    got=json.loads(t.ssh('python3 -c '+shlex.quote(STAGE),input=json.dumps(q),timeout=600))
    assert got==dict(name=name,sha256=sha,bytes=len(raw));receipts.append(got)
   (ROOT/f'runtime-stage-worker-{w}.json').write_text(json.dumps({'at':time.time(),'inputs':receipts,'node_id':b['node_id']}))
   env=dict(TPU_NAME=b['identity']['tpu_name'],EXPECTED_TPU=b['identity']['tpu_name'],TPU_ZONE='us-central1-b',TPU_WORKER_COUNT='8',COT_EXPECTED_RESTORE_STEP='2')
   q=dict(attempt=attempt,inputs=receipts,env=env,installer=(S/'install_interpreter.py').read_text(),python_sha256=stage.PYTHON_SHA)
   got=json.loads(t.ssh('python3 -c '+shlex.quote(START),input=json.dumps(q),timeout=600))
   (ROOT/f'runtime-dispatch-worker-{w}.json').write_text(json.dumps(got,indent=2)+'\n');print('SETUP_DISPATCHED',w,flush=True)
  with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(worker,selected))
if __name__=='__main__':main()
