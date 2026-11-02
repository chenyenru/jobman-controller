import sqlite3,json,concurrent.futures,pathlib
from jobman.config import load_queue
from jobman.cloud import CloudRuntime
c=sqlite3.connect('file:/home/rebecca/.local/state/jobman/jobman.db?mode=ro',uri=True);c.row_factory=sqlite3.Row
rows=[dict(x) for x in c.execute("select r.id,r.queue_name,r.slot,r.tpu_name,r.status,q.config_path,q.supervisor_pid from resources r join queues q on q.name=r.queue_name where q.status='RUNNING' and r.status in ('PROVISIONING','ERROR')")]
def inspect(r):
 try:
  r['supervisor_cmd']=pathlib.Path('/proc/'+str(r['supervisor_pid'])+'/cmdline').read_text().replace('\0',' ')
  r['cloud']=CloudRuntime(load_queue(r['config_path'])).resource_states(r['tpu_name'])
 except Exception as e:r['error']=str(e)
 return r
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool: results=list(pool.map(inspect,rows))
pathlib.Path('/home/rebecca/queue-recovery-20260914/inspection.json').write_text(json.dumps(results,indent=2))
for r in results:print(r['id'],r.get('cloud',r.get('error')),'adopt='+str('--adopt-existing' in r.get('supervisor_cmd','')),flush=True)
