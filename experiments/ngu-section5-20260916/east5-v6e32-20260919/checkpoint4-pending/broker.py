from common import *
from checkpoint_policy import checkpoint_due,local_state_usable
import threading,hmac,traceback,fcntl,subprocess
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlsplit
from google.cloud import storage

class BatchQueue:
 def __init__(self,cursor):
  self.start=self.assign=self.scan=cursor;self.received={};self.accepted=[];self.next_cursor=cursor
 def task(self):
  if len(self.accepted)==8:return {'done':True}
  # Bound work ahead of a straggler without changing ordered dataset selection.
  if self.assign-self.scan>=16:return {'wait':True}
  cursor=self.assign;self.assign+=1;return {'cursor':cursor}
 def result(self,cursor,group):
  if cursor<self.start or cursor>=self.assign:raise ValueError('Unassigned cursor')
  if cursor in self.received:return
  if len(group['completions'])!=16:raise ValueError('Logical group must contain 16 completions')
  self.received[cursor]=group
  while self.scan in self.received and len(self.accepted)<8:
   group=self.received[self.scan];hits=sum(c['correct'] for c in group['completions'])
   if 0<hits<16:self.accepted.append(group)
   self.scan+=1;self.next_cursor=self.scan

claim=json.loads((R/'claim.json').read_text());p=config();lock=threading.RLock()
state={'phase':'WAITING_FOR_WORKERS','step':19};ready={};results={};command={'id':'none','kind':'wait'};queue=None;batches={}
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def handle_request(self):
  if not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+claim['claim_token']):self.send_error(403);return
  try:
   path=urlsplit(self.path).path;payload={}
   if self.command=='POST':
    size=int(self.headers.get('Content-Length','0'))
    if not 0<=size<=64*1024**2:raise ValueError('Oversized request')
    payload=json.loads(self.rfile.read(size))
   with lock:
    if path=='/state':answer=dict(state)
    elif path=='/ready':ready[int(payload['worker'])]=payload;answer={'ok':True}
    elif path.startswith('/command/'):answer=dict(command)
    elif path=='/result':results[int(payload['worker'])]=payload;answer={'ok':True}
    elif path=='/task':
     if payload['step']!=state['step'] or queue is None:raise ValueError('Stale rollout')
     answer=queue.task()
    elif path=='/group':
     if payload['step']!=state['step'] or queue is None:raise ValueError('Stale rollout')
     queue.result(payload['cursor'],payload['group']);save(R/f"step-{state['step']:05d}"/f"group-{payload['cursor']:08d}.json",payload['group']);answer={'ok':True}
    elif path.startswith('/batch/'):answer=batches[int(path.rsplit('/',1)[1])]
    else:raise ValueError('Unknown endpoint')
   raw=json.dumps(answer).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
  except Exception as e:
   self.send_error(409,type(e).__name__+': '+str(e)[:160])
 do_GET=handle_request;do_POST=handle_request

def record(phase_name,**kw):
 with lock:state.update(phase=phase_name,**kw)
 save(R/'coordinator-status.json',dict(state,at=time.time(),run_id=claim['run_id'],workers_ready=len(ready)))
 print(phase_name,kw,flush=True)
def dispatch(kind,step):
 global command,results
 with lock:
  results={};command=dict(id=claim['run_id']+'-'+str(step)+'-'+kind,kind=kind,step=step)
 record(kind.upper(),optimizer_step=step)
 while True:
  with lock:current=dict(results)
  failures=[v for v in current.values() if v.get('exit_code')!=0]
  if failures:raise RuntimeError('Worker phase failed: '+json.dumps(failures))
  if len(current)==8:return current
  time.sleep(5);record(kind.upper(),optimizer_step=step,workers_finished=len(current))

def main():
 global state,queue,batches,command
 marker=(R/'broker.lock').open('a');fcntl.flock(marker,fcntl.LOCK_EX|fcntl.LOCK_NB)
 imported=json.loads((R/'imported.json').read_text());state.update(imported)
 prior=R/'latest-committed.json'
 if prior.exists():
  latest=json.loads(prior.read_text())
  if latest['step']<19:raise ValueError('Checkpoint rollback')
  state.update(latest)
 local=R/'latest-local.json'
 if local.exists():
  candidate=json.loads(local.read_text())
  if candidate['step']>=state['step'] and local_state_usable(candidate,R,claim['run_id']):state.update(candidate)
 server=ThreadingHTTPServer(('0.0.0.0',18777),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
 deadline=time.time()+600
 while len(ready)!=8:
  if time.time()>deadline:raise RuntimeError('Not all eight agents registered')
  time.sleep(2)
 import wandb
 w=wandb.init(entity='yec01764',project='ngu-base-replication',id='qwen3-deepscaler-v6e32-'+claim['run_id'][:8],name='qwen3-4b-deepscaler-multihost-v6e32',config=p,resume='allow',dir=str(R))
 save(R/'wandb.json',{'url':w.url});state['wandb_url']=w.url
 b=storage.Client(project='vision-mix').get_bucket('rebecca_east5');assert b.location.upper()=='US-EAST5'
 hf_process=None
 while state['step']<1000:
  step=state['step'];prefix=imported['prefix']+f'/step-{step+1:05d}';state['next_durable_checkpoint']='gs://'+b.name+'/'+prefix;state['next_checkpoint']=str(R/'handoff'/claim['run_id']/f'step-{step+1:05d}')
  queue=BatchQueue(state['next_cursor']);batch_path=R/f'step-{step:05d}'/'accepted-batch.json'
  if batch_path.exists():
   cached=json.loads(batch_path.read_text())
   assert cached['step']==step and cached['start_cursor']==state['next_cursor']
   batches={i:b for i,b in enumerate(cached['batches'])}
   assert len(batches)==8 and all(b['protocol_hash']==p['protocol_hash'] for b in batches.values())
   queue.accepted=[b['group'] for b in batches.values()];queue.next_cursor=batches[0]['next_cursor']
   record('REUSING_ACCEPTED_BATCH',optimizer_step=step)
  else:
   dispatch('rollout',step)
   if len(queue.accepted)!=8:raise RuntimeError('Incomplete accepted batch')
   denominator=sum(len(c['tokens']) for g in queue.accepted for c in g['completions'])
   reward=sum(c['correct'] for g in queue.accepted for c in g['completions'])/128
   batches={i:dict(group=g,denominator=denominator,accepted_reward_mean=reward,next_cursor=queue.next_cursor,attempted_groups=queue.next_cursor-queue.start,protocol_hash=p['protocol_hash']) for i,g in enumerate(queue.accepted)}
   save(batch_path,dict(step=step,start_cursor=queue.start,batches=list(batches.values())))
  done=dispatch('update',step);update=done[0]['update']
  if any(v['update']['optimizer_step']!=step+1 for v in done.values()):raise ValueError('Worker optimizer steps differ')
  local=dict(step=step+1,weights=state['next_checkpoint']+'/weights',training=state['next_checkpoint']+'/training',next_cursor=queue.next_cursor,protocol_hash=p['protocol_hash'],dataset_revision=p['dataset_revision'],seed=p['seed'],update=update,at=time.time(),run_id=claim['run_id'],durable=False)
  if not local_state_usable(local,R,claim['run_id']):raise RuntimeError('Incomplete local handoff')
  due=checkpoint_due(step+1,interval=p['checkpoint_policy']['save_every_optimizer_steps'])
  if any(v['update']['durable_checkpoint']!=due for v in done.values()):raise RuntimeError('Checkpoint cadence differs across workers')
  if due:
   for part in ['weights','training']:
    if not b.blob(prefix+'/'+part+'/_METADATA').exists(timeout=30):raise RuntimeError('Incomplete durable checkpoint '+part)
   committed=dict(local,weights=state['next_durable_checkpoint']+'/weights',training=state['next_durable_checkpoint']+'/training',durable=True)
   b.blob(prefix+'/COMMITTED.json').upload_from_string(json.dumps(committed,sort_keys=True),content_type='application/json',if_generation_match=0,timeout=60)
   save(R/'latest-committed.json',committed)
  save(R/'latest-local.json',local);state.update(local);record('PROGRESSING',optimizer_step=step+1,durable_checkpoint=due)
  w.log({k:v for k,v in update.items() if isinstance(v,(int,float))},step=step+1)
  if due and (step+1)%p['checkpoint_policy']['hf_upload_every_optimizer_steps']==0 and (R/'hf-token').is_file() and (hf_process is None or hf_process.poll() is not None):
   try:
    with (R/('hf-publish-'+claim['run_id']+'.log')).open('ab') as log:hf_process=subprocess.Popen([str(T/'venv/bin/python'),str(R/'hf_publish.py'),str(step+1)],stdout=log,stderr=subprocess.STDOUT)
   except OSError as exc:save(R/'hf-error.json',dict(step=step+1,error=str(exc),at=time.time()))

 with lock:command={'id':'complete','kind':'complete'}
 if hf_process is not None:hf_process.wait()
 if (R/'hf-token').is_file():
  subprocess.run([str(T/'venv/bin/python'),str(R/'hf_publish.py'),'1000'],check=True)
 else:save(R/'hf-upload-status.json',dict(phase='TOKEN_TRANSFER_APPROVAL_REQUIRED',optimizer_step=1000))
 record('COMPLETED',optimizer_step=1000);w.finish();server.shutdown()
if __name__=='__main__':
 try:main()
 except BaseException as e:
  record('FAILED',error=str(e));traceback.print_exc();raise
