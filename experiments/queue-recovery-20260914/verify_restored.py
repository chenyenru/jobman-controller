import json,pathlib,concurrent.futures,time
from jobman.config import load_queue
from jobman.cloud import CloudRuntime
from jobman.database import Database
root=pathlib.Path('/home/rebecca/queue-recovery-20260914'); db=Database()
rows=[]
for name in ['results.jsonl','terminal-results.jsonl']:
 p=root/name
 if p.exists():rows += [json.loads(x) for x in p.read_text().splitlines() if json.loads(x).get('outcome')=='requested']
def check(r):
 try:
  q=db.queue(r['id'].rsplit(':',1)[0]);r['cloud']=CloudRuntime(load_queue(q['config_path'])).resource_states(r['name']);r['checked_at']=time.time()
 except Exception as e:r['verify_error']=str(e)
 return r
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(check,rows))
(root/'verification.json').write_text(json.dumps(results,indent=2))
for r in results:print(r['id'],r.get('cloud',r.get('verify_error')))
