from pathlib import Path
import os,sys,json,time,subprocess,socket,re,signal,hashlib
R=Path('/home/rebecca/geo3k-parity-20260919');worker=int(sys.argv[1]);attempt=sys.argv[2]
P=json.loads((R/'protocol.json').read_text());manifest=hashlib.sha256((R/'protocol.json').read_bytes()).hexdigest()
log=R/'logs'/f'worker-{worker}.log';status=R/'status'/f'worker-{worker}.json'
log.parent.mkdir(exist_ok=True);status.parent.mkdir(exist_ok=True)
step=None;progress_at=None;url=None;phase='initializing';child=None;offset=0;buffer=''
pattern=re.compile(r'^INFO:qwen3vl\.grpo\.runner:\[step \d+\] optimizer_step=(\d+).*loss=',re.M)
def write(state,rc=None):
 payload=dict(experiment_id=P['experiment_id'],attempt_id=attempt,worker=worker,hostname=socket.gethostname(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),wrapper_pid=os.getpid(),child_pid=child.pid if child else None,heartbeat_at=time.time(),phase=phase,state=state,exit_code=rc,optimizer_step=step,progress_observed_at=progress_at,total_optimizer_steps=80,manifest_sha256=manifest,wandb_url=url,log_path=str(log))
 tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(payload));tmp.replace(status)
def refresh():
 global step,progress_at,url,phase,offset,buffer
 with log.open() as f:f.seek(offset);chunk=f.read(2_000_000);offset=f.tell()
 text=buffer+chunk;lines=text.split('\n');buffer=lines.pop();text='\n'.join(lines)
 matches=pattern.findall(text)
 if matches:
  value=max(map(int,matches))
  if step is None or value>step:step=value;progress_at=time.time();phase='training'
 if 'PARITY_EVAL_START' in text:phase='evaluating'
 if 'PARITY_EVAL_RESULT=' in text:phase='training' if step else 'initializing'
 if 'rolling out' in text:phase='rollout'
 for match in re.findall(r'https://wandb.ai/[^\s]+/runs/[A-Za-z0-9_-]+',text):url=match
write('RUNNING')
with log.open('a',buffering=1) as f:
 f.write(f'PARITY_ATTEMPT_START {attempt} worker={worker}\n');offset=f.tell()
 child=subprocess.Popen([str(R/'venv/bin/python'),'-u',str(R/'entry.py'),'--config',str(R/'config.yaml')],stdout=f,stderr=subprocess.STDOUT,cwd=R/'source',env=os.environ.copy())
 def forward(sig,frame):
  if child.poll() is None:child.send_signal(sig)
 signal.signal(signal.SIGTERM,forward);signal.signal(signal.SIGINT,forward)
 while child.poll() is None:refresh();write('RUNNING');time.sleep(10)
 refresh();phase='finished' if child.returncode==0 and step==80 else 'failed';write('SUCCEEDED' if phase=='finished' else 'FAILED',child.returncode)
sys.exit(child.returncode)
