from pathlib import Path
import json,subprocess,concurrent.futures,shlex
ROOT=Path('/home/rebecca/geo3k-parity-20260919')
TPU='rebecca-jobman-us-central1-b-v6e32-five-rf104f7fb2779626ee879'
RESOURCE='us-central1-b-v6e32-five-20260915:4'
ZONE='us-central1-b'
EXPERIMENT='qwen3vl-2b-geo3k-verl-parity-20260919'
KEY='/home/rebecca/.ssh/google_compute_engine'

def cloud():
 p=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',TPU,'--project=vision-mix','--zone='+ZONE,'--format=json'],capture_output=True,text=True,timeout=60,check=True)
 d=json.loads(p.stdout)
 assert d['state']=='READY' and d['acceleratorType']=='v6e-32' and len(d['networkEndpoints'])==8
 (ROOT/'cloud.json').write_text(json.dumps(d))
 return d

def hosts():return [e['accessConfig']['externalIp'] for e in json.loads((ROOT/'cloud.json').read_text())['networkEndpoints']]
def ssh_options(i):
 from jobman.board_probe import _known_host_aliases
 trust=Path('/home/rebecca/.ssh/google_compute_known_hosts')
 node=json.loads((ROOT/'cloud.json').read_text());aliases=_known_host_aliases(node,8,trust)
 return ['-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(trust),'-o','HostKeyAlias='+aliases[i]]
def ssh(i,command,timeout=60):
 return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',*ssh_options(i),'-i',KEY,'rebecca@'+hosts()[i],command],capture_output=True,text=True,timeout=timeout)
def parallel(command,timeout=60):
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as p:
  return list(p.map(lambda i:ssh(i,command(i) if callable(command) else command,timeout),range(8)))
def idle():
 code="from pathlib import Path; import subprocess,json,time,socket; d=[str(p) for p in Path('/dev/vfio').iterdir() if p.name.isdecimal()]; assert len(d)==4,d; r=subprocess.run(['sudo','-n','fuser',*d],capture_output=True,text=True,timeout=10); assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(), 'TPU occupied or evidence incomplete'; print(json.dumps(dict(host=socket.gethostname(),devices=d,idle=True,at=time.time())))"
 results=parallel('python3 -c '+shlex.quote(code))
 (ROOT/'idle-evidence.json').write_text(json.dumps([dict(worker=i,rc=r.returncode,stdout=r.stdout,stderr=r.stderr) for i,r in enumerate(results)],indent=2))
 assert all(r.returncode==0 for r in results),'Not all workers verified idle'
 return results
if __name__=='__main__':
 cloud();idle();print('READY and IDLE: eight workers, 32 chips')
