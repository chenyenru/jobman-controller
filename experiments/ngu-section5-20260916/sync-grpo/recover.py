"""Controller-side bounded retry of verified transient failures, same exact host."""
from ops import *
import re
TRANSIENT=re.compile(r'ServiceUnavailable|DeadlineExceeded|ConnectionResetError|ConnectionError|TimeoutError|UNAVAILABLE|HTTP (?:502|503|504)|Connection reset by peer',re.I)
def recover(database,store,claim,worker,tail):
 if worker.get('exit_code') in (None,0):return {'action':'none','reason':'No confirmed failed worker exit'}
 if not TRANSIENT.search(tail):return {'action':'blocked','reason':'Failure requires targeted diagnosis; unchanged recipe is not blindly retried'}
 run=next(x for x in store.rows() if x['run_id']==claim['run_id'])
 assert run['state'] in ['RUNNING','UNKNOWN'] and run['tpu_name']==TPU and run['resource_id']==RID
 identity=database.resource_observation_identity(RID)
 assert identity['tpu_name']==TPU and identity['zone']=='europe-west4-a' and identity['accelerator']=='v6e-8'
 node=json.loads(subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',TPU,'--zone=europe-west4-a','--project=vision-mix','--format=json'],capture_output=True,text=True,check=True,timeout=90).stdout)
 assert node['state']=='READY' and node['acceleratorType']=='v6e-8' and len(node['networkEndpoints'])==1
 assert node['networkEndpoints'][0]['accessConfig']['externalIp']=='34.6.193.221','Replacement host requires trusted staging and full-state restore adapter'
 # This local receipt survives controller restart and bounds retries per committed step.
 step=rpc("import json,pathlib;r=pathlib.Path("+repr(str(R))+");a=json.loads((r/'latest-committed.json').read_text());p=json.loads((r/'production-approved.json').read_text());assert a['optimizer_step']>=1;assert p['protocol_hash']==json.loads((r/'protocol.json').read_text())['protocol_hash'];print(json.dumps(a['optimizer_step']))")
 ledger=json.loads((R/'automatic-retries.json').read_text()) if (R/'automatic-retries.json').exists() else {}
 key=str(step);attempts=ledger.get(key,[])
 if len(attempts)>=2:return {'action':'blocked','reason':'Two automatic retries at this committed step have already been used'}
 if attempts:
  previous=attempts[-1]
  active=ssh('sudo -n systemctl show '+previous['unit']+' --property=ActiveState --value').strip()
  if active in ['active','activating']:return {'action':'waiting','reason':'Previously dispatched exact unit is still active'}
  if worker.get('systemd_unit')!=previous['unit']:return {'action':'blocked','reason':'Previous attempt did not publish a matching tracked status; inspect its unit log'}
 tag=f'auto-s{step}-{len(attempts)+1}';unit='ngu-sync-grpo-'+tag
 # A receipt is consumed before dispatch. An uncertain transport is never retried
 # by launching another unit: inspect this deterministic unit on the next turn.
 proof=rpc("import json,pathlib,subprocess,time;r=pathlib.Path("+repr(str(R))+");c=json.loads((r/'claim.json').read_text());s=json.loads((r/'worker-status.json').read_text());assert pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()==c['boot_id'];assert s['exit_code'] not in (None,0);f=subprocess.run(['sudo','-n','fuser',*[f'/dev/vfio/{i}' for i in range(8)]],capture_output=True,text=True);assert f.returncode==1 and not f.stdout.strip() and not f.stderr.strip();print(json.dumps({'at':time.time(),'idle':True,'previous_unit':s['systemd_unit']}))")
 if any(a.get('status')=='dispatching' for rows in ledger.values() for a in rows):return {'action':'blocked','reason':'Prior launch dispatch is uncertain; inspect its exact unit before any retry'}
 receipt={'unit':unit,'at':time.time(),'status':'dispatching','proof':proof};attempts.append(receipt);ledger[key]=attempts;save(R/'automatic-retries.json',ledger)
 ssh('sudo -n systemd-run --unit='+unit+' --uid=rebecca --property=LimitMEMLOCK=infinity --property=LimitNOFILE=1048576 --property=WorkingDirectory='+str(R)+' '+T+'/venv/bin/python -u '+str(R/'wrapper.py'))
 receipt['status']='dispatched';save(R/'automatic-retries.json',ledger)
 return {'action':'restarted','unit':unit,'from_optimizer_step':step}
