from pathlib import Path
import os,sys,json,time,subprocess,socket,re,signal,hashlib
R=Path('/home/rebecca/geo3k-8b-v5p64-20261009');worker=int(sys.argv[1]);attempt=sys.argv[2]
P=json.loads((R/'protocol-diag4096.json').read_text());manifest=hashlib.sha256((R/'protocol-diag4096.json').read_bytes()).hexdigest()
log=R/'logs'/f'diag-worker-{worker}.log';status=R/'status'/f'diag-worker-{worker}.json'
log.parent.mkdir(exist_ok=True);status.parent.mkdir(exist_ok=True)
phase='initializing';child=None;offset=0;buffer='';rank=None;done=False;chunks=0
rank_re=re.compile(r'DIAG_EVAL_START rank=(\d+)')
chunk_re=re.compile(r'rollout chunk (\d+)/7 done')
def write(state,rc=None):
 payload=dict(experiment_id=P['experiment_id'],attempt_id=attempt,worker=worker,jax_rank=rank,hostname=socket.gethostname(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),wrapper_pid=os.getpid(),child_pid=child.pid if child else None,heartbeat_at=time.time(),phase=phase,state=state,exit_code=rc,optimizer_step=0,eval_chunks_done=chunks,eval_chunks_total=7,total_optimizer_steps=0,manifest_sha256=manifest,log_path=str(log))
 tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(payload));tmp.replace(status)
def refresh():
 global phase,offset,buffer,rank,done,chunks
 with log.open() as f:f.seek(offset);chunk=f.read(2_000_000);offset=f.tell()
 text=buffer+chunk;lines=text.split('\n');buffer=lines.pop();text='\n'.join(lines)
 m=rank_re.search(text)
 if m:rank=int(m.group(1));phase='evaluating'
 found=[int(x) for x in chunk_re.findall(text)]
 if found and phase=='evaluating':chunks=max(chunks,max(found))
 if 'DIAG_EVAL_WRITTEN=' in text:phase='written'
 if 'DIAG_EVAL_COMPLETE' in text:done=True
write('RUNNING')
with log.open('a',buffering=1) as f:
 f.write(f'DIAG_ATTEMPT_START {attempt} worker={worker}\n');offset=f.tell()
 child=subprocess.Popen([str(R/'venv/bin/python'),'-u',str(R/'diag_entry.py'),'--config',str(R/'config-diag4096.yaml')],stdout=f,stderr=subprocess.STDOUT,cwd=R/'source',env=os.environ.copy())
 def forward(sig,frame):
  if child.poll() is None:child.send_signal(sig)
 signal.signal(signal.SIGTERM,forward);signal.signal(signal.SIGINT,forward)
 while child.poll() is None:refresh();write('RUNNING');time.sleep(10)
 refresh();ok=child.returncode==0 and done;phase='finished' if ok else 'failed';write('SUCCEEDED' if ok else 'FAILED',child.returncode)
sys.exit(child.returncode)
