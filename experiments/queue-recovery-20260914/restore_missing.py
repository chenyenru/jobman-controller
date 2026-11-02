import json,pathlib,fcntl,sqlite3,time,subprocess
from jobman.config import load_queue
from jobman.cloud import CloudRuntime
from jobman.database import Database
root=pathlib.Path('/home/rebecca/queue-recovery-20260914')
lock=(root/'restore.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
db=Database(); seen=set(); validated=set()
previous=[json.loads(s) for s in (root/'results.jsonl').read_text().splitlines()]
processed={x['id'] for x in previous}
quota_zones={x['zone'] for x in previous if 'QueuedResourcePerProjectPerZone' in x.get('error','')}
original_run=CloudRuntime._run
def bounded_run(self, command, **kwargs):
 if 'queued-resources' in command and 'create' in command:command=[*command,'--async']
 return original_run(self,command,**kwargs)
CloudRuntime._run=bounded_run
for r in json.loads((root/'inspection.json').read_text()):
 if r.get('cloud')!=['NOT_FOUND','NOT_FOUND'] or r['id'] in processed:continue
 cfg=load_queue(r['config_path']); key=(cfg.config.tpu.project,cfg.config.tpu.zone,r['tpu_name'])
 if key in seen:continue
 seen.add(key); result={'id':r['id'],'name':r['tpu_name'],'zone':cfg.config.tpu.zone,'at':time.time()}
 try:
  if cfg.config.tpu.zone in quota_zones:raise ValueError('Queued-resource count quota exhausted in this zone; no repeat create attempted')
  current=db.resource(r['id'])
  if current['tpu_name']!=r['tpu_name']:raise ValueError('Resource identity changed')
  cmd=pathlib.Path('/proc/'+str(r['supervisor_pid'])+'/cmdline').read_text()
  if '--adopt-existing' not in cmd:raise ValueError('Supervisor no longer in preservation mode')
  c=sqlite3.connect('file:/home/rebecca/.local/state/jobman/jobman.db?mode=ro',uri=True)
  owners=c.execute("select run_id from external_runs where resource_id=? and state in ('LAUNCHING','RUNNING','UNKNOWN')",(r['id'],)).fetchall();c.close()
  if owners:raise ValueError('Unresolved external owner; adapter recovery required')
  runtime=CloudRuntime(cfg)
  regionkey=(cfg.config.storage.bucket,cfg.config.tpu.zone)
  if regionkey not in validated:runtime.validate_bucket_region();validated.add(regionkey)
  print('REQUESTING',r['id'],flush=True)
  runtime.request_capacity(r['tpu_name'])
  db.update_resource(r['id'],'PROVISIONING')
  result['outcome']='requested'
 except Exception as e:
  result['outcome']='blocked';result['error']=str(e)
  if 'QueuedResourcePerProjectPerZone' in str(e):quota_zones.add(cfg.config.tpu.zone)
 with (root/'results.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
 print(json.dumps(result),flush=True)
