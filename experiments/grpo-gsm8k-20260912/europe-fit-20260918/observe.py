import sys,json,subprocess,shlex,base64,hashlib
from pathlib import Path
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_cloud_reader import ExactTpuReader
from jobman.database import Database
from jobman.board_probe import _known_host_aliases
R=Path('/home/rebecca/grpo-gsm8k-20260912');job='gemma4-grpo-v6e8-west4-fit-20260918-r3'
i=Database().resource_observation_identity('europe-west4-v6e8-extra-20260914:0');n=ExactTpuReader().describe(i)
a=_known_host_aliases(n,1,Path('/home/rebecca/.ssh/google_compute_known_hosts'))[0];ep=n['networkEndpoints'][0];ip=ep.get('accessConfig',{}).get('externalIp') or ep['ipAddress']
backup=R/'europe-fit-20260918'/'saved-chunks';backup.mkdir(exist_ok=True)
known=[]
for manifest in backup.glob('*/chunk-0000.json'):
 try:
  if hashlib.sha256(manifest.with_suffix('.npz').read_bytes()).hexdigest()==json.loads(manifest.read_text())['payload_sha256']:known.append(manifest.parent.name)
 except (OSError,ValueError,KeyError):pass
code='''import pathlib,json,time,subprocess,base64,re,hashlib,os
r=pathlib.Path('/home/rebecca/grpo-gsm8k-20260912');job=JOB
out={'observed_at':time.time()}
p=r/(job+'.worker-0.status.json');out['status']=json.loads(p.read_text()) if p.exists() else None
if out['status']:
 rows=subprocess.run(['ps','-u','rebecca','-o','pid=,ppid=,pcpu=,rss=,etimes=,comm='],capture_output=True,text=True,check=True).stdout.splitlines()
 selected={out['status']['wrapper_pid']}
 for _ in range(12):
  selected.update(int(row.split()[0]) for row in rows if int(row.split()[1]) in selected)
 out['training_processes']=[row for row in rows if int(row.split()[0]) in selected]
 out['cpu_clock_ticks']=os.sysconf('SC_CLK_TCK');out['training_cpu_ticks']={}
 for pid in selected:
  try:
   fields=(pathlib.Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
   out['training_cpu_ticks'][str(pid)]=int(fields[11])+int(fields[12])
  except OSError:pass
 p=pathlib.Path('/proc')/str(out['status']['child_pid'])
 out['process_alive']=p.exists()
 if p.exists():
  out['process_stat']=(p/'stat').read_text()
  out['process_memory']=[line for line in (p/'status').read_text().splitlines() if line.startswith(('VmRSS:','VmHWM:','Threads:'))]
for name,limit in [(job+'.worker-0.log',5000),(job+'.worker-0.audit/residency.jsonl',2500),(job+'.worker-0.audit/stages.jsonl',1600)]:
 p=r/name
 if p.exists():
  out[name+'.bytes']=p.stat().st_size
  if name.endswith('.log') and out['status'] and out['status'].get('exit_code') is not None:limit=50000
  with p.open('rb') as f:f.seek(max(0,p.stat().st_size-limit));out[name]=f.read().decode(errors='replace')
residency=r/(job+'.worker-0.audit/residency.jsonl')
if residency.exists():
 rows=residency.read_text().splitlines()
 if rows:
  row=json.loads(rows[-1]);out['residency_summary']={k:v for k,v in row.items() if k!='memory'}
  out['residency_summary']['devices']=[{'device':d['device'],**{k:v for k,v in d['stats'].items() if k in ('bytes_in_use','peak_bytes_in_use','bytes_limit')}} for d in row['memory']]
result=r/(job+'.worker-0.audit/smoke-result.json')
if result.exists():out['result']=json.loads(result.read_text())
out['saved_chunks']={}
stages=r/(job+'.worker-0.audit/stages.jsonl')
if stages.exists():
 for line in stages.read_text().splitlines():
  row=json.loads(line)
  if row.get('phase')!='prepared_batch_saved':continue
  path=pathlib.Path(row['path']);key=path.name
  if key in KNOWN or not re.fullmatch('[0-9a-f]{64}',key) or path.parent!=r/'step-zero-update-cache':continue
  manifest=(path/'chunk-0000.json').read_bytes();payload=(path/'chunk-0000.npz').read_bytes()
  if hashlib.sha256(payload).hexdigest()!=json.loads(manifest)['payload_sha256']:raise ValueError('Prepared chunk checksum changed')
  out['saved_chunks'][key]={'manifest':base64.b64encode(manifest).decode(),'payload':base64.b64encode(payload).decode()}
print(json.dumps(out))
'''.replace('JOB',repr(job)).replace('KNOWN',repr(known))
c=['ssh','-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=/home/rebecca/.ssh/google_compute_known_hosts','-o','HostKeyAlias='+a,'-o','ConnectTimeout=15','rebecca@'+ip,'python3 -c '+shlex.quote(code)]
p=subprocess.run(c,text=True,capture_output=True,timeout=45)
if p.returncode:raise RuntimeError(p.stderr[-800:])
s=json.loads(p.stdout)
previous_path=R/'europe-fit-20260918/current.json'
if previous_path.exists():
 previous=json.loads(previous_path.read_text());elapsed=s['observed_at']-previous['observed_at']
 if elapsed>0 and previous.get('training_cpu_ticks') and s.get('training_cpu_ticks'):
  s['recent_cpu_cores']={pid:round((ticks-previous['training_cpu_ticks'][pid])/s['cpu_clock_ticks']/elapsed,3) for pid,ticks in s['training_cpu_ticks'].items() if pid in previous['training_cpu_ticks']}
s['backed_up_chunks']=[]
for key,entry in s.pop('saved_chunks',{}).items():
 manifest=base64.b64decode(entry['manifest']);payload=base64.b64decode(entry['payload'])
 if hashlib.sha256(payload).hexdigest()!=json.loads(manifest)['payload_sha256']:raise ValueError('Backup checksum mismatch')
 target=backup/key;target.mkdir(exist_ok=True)
 for name,data in [('chunk-0000.npz',payload),('chunk-0000.json',manifest)]:
  temporary=target/(name+'.tmp');temporary.write_bytes(data);temporary.replace(target/name)
 s['backed_up_chunks'].append(key)
(R/'europe-fit-20260918/current.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
