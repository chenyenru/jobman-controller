from pathlib import Path
import os,sys,json,time,subprocess,socket,re,signal,hashlib
R=Path('/home/rebecca/geo3k-8b-v5-v5p64-20261013');worker=int(sys.argv[1]);attempt=sys.argv[2];extra=sys.argv[3:]
P=json.loads((R/'protocol-train.json').read_text());manifest=hashlib.sha256((R/'protocol-train.json').read_bytes()).hexdigest()
total=P['training']['optimizer_updates']
log=R/'logs'/f'train-worker-{worker}.log';status=R/'status'/f'train-worker-{worker}.json'
log.parent.mkdir(exist_ok=True);status.parent.mkdir(exist_ok=True)
step=None;progress_at=None;url=None;phase='initializing';child=None;offset=0;buffer='';durable=None;done=False;restored=None
pattern=re.compile(r'^INFO:qwen3vl\.grpo\.runner:\[step \d+\] optimizer_step=(\d+) loss=',re.M)
def write(state,rc=None):
 payload=dict(experiment_id=P['experiment_id'],attempt_id=attempt,worker=worker,hostname=socket.gethostname(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),wrapper_pid=os.getpid(),child_pid=child.pid if child else None,heartbeat_at=time.time(),phase=phase,state=state,exit_code=rc,optimizer_step=step,progress_observed_at=progress_at,total_optimizer_steps=total,latest_durable_step=durable,restored_step=restored,manifest_sha256=manifest,wandb_url=url,log_path=str(log))
 tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(payload));tmp.replace(status)
def refresh():
 global step,progress_at,url,phase,offset,buffer,durable,done,restored
 with log.open() as f:f.seek(offset);chunk=f.read(2_000_000);offset=f.tell()
 text=buffer+chunk;lines=text.split('\n');buffer=lines.pop();text='\n'.join(lines)
 matches=pattern.findall(text)
 if matches:
  value=max(map(int,matches))
  if step is None or value>step:step=value;progress_at=time.time();phase='training'
 if 'TRAIN_EVAL_START' in text:phase='evaluating'
 if 'TRAIN_EVAL_RESULT=' in text or 'train_eval_complete' in text:phase='training' if step else 'initializing'
 if 'Resuming full train state' in text:phase='restoring'
 for m in re.findall(r'DURABLE_CHECKPOINT_STEP=(\d+)',text):durable=max(durable or 0,int(m))
 for m in re.findall(r'RESTORED_CHECKPOINT_STEP=(\d+)',text):
  restored=int(m);durable=max(durable or 0,restored)
  if step is None or restored>step:step=restored  # restored progress, not new progress: progress_at unchanged
 for m in re.findall(r'https://wandb.ai/[^\s]+/runs/[A-Za-z0-9_-]+',text):url=m
 if 'TRAINING_COMPLETE' in text:done=True
write('RUNNING')
with log.open('a',buffering=1) as f:
 f.write(f'TRAIN_ATTEMPT_START {attempt} worker={worker} extra={extra}\n');offset=f.tell()
 child=subprocess.Popen([str(R/'venv/bin/python'),'-u',str(R/'train_entry.py'),'--config',str(R/'config-train.yaml'),*extra],stdout=f,stderr=subprocess.STDOUT,cwd=R/'source',env=os.environ.copy())
 def forward(sig,frame):
  if child.poll() is None:child.send_signal(sig)
 signal.signal(signal.SIGTERM,forward);signal.signal(signal.SIGINT,forward)
 while child.poll() is None:refresh();write('RUNNING');time.sleep(10)
 refresh();ok=child.returncode==0 and done and step==total;phase='finished' if ok else 'failed';write('SUCCEEDED' if ok else 'FAILED',child.returncode)
sys.exit(child.returncode)
