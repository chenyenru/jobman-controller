"""Read-only streaming watch of the exact tracked worker; no scheduler changes."""
import shlex
import subprocess

remote = r'''
import json,re,time
from pathlib import Path
root=Path('/home/rebecca/grpo-gsm8k-20260912')
job='gemma4-base-grpo-v6e8-host-optimizer-smoke-20260916-r6'
status=root/(job+'.worker-0.status.json')
log=root/(job+'.worker-0.log')
offset=0; previous=None
pattern=re.compile(r'HOST_OPTIMIZER|GRPO_MEMORY|Error|error|Traceback|wandb|W&B|compil|[Rr]estor|[Gg]enerat|[Rr]eward|Actor Training|GRPO_SMOKE|shard|Init model|Memory statistics|GRPO_|out.of.memory')
secret=re.compile(r'(?i)(api.key|password|authorization|bearer |hf_[A-Za-z0-9]{10})')
for _ in range(480):
 if status.exists():
  state=json.loads(status.read_text())
  key=(state.get('state'),state.get('phase'),state.get('optimizer_step'),state.get('wandb',{}).get('url'))
  if key!=previous:
   print('STATUS '+json.dumps(state),flush=True);previous=key
  if log.exists():
   with log.open('rb') as f:
    f.seek(offset); block=f.read(1024*1024); offset=f.tell()
   lines=[line for line in block.decode(errors='replace').splitlines() if pattern.search(line) and not secret.search(line)]
   if lines: print('LOG '+ '\n'.join(lines[-18:]),flush=True)
  if state.get('state') in ('FAILED','SUCCEEDED'):
   if log.exists(): print('FINAL_TAIL '+log.read_text(errors='replace')[-16000:],flush=True)
   break
 time.sleep(10)
else: print('WATCH_TIMEOUT',flush=True)
'''
subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh','rebecca-us-east5-v6e-8-machine-7',
                '--project=vision-mix','--zone=us-east5-b','--worker=0',
                '--command=python3 -u -c '+shlex.quote(remote)],check=True,timeout=4860)
