import sys,json,subprocess,shlex,time
from pathlib import Path
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_cloud_reader import ExactTpuReader
from jobman.database import Database
from jobman.board_probe import _known_host_aliases
ROOT=Path(__file__).parent
from topology import placement
WORKERS=placement()['workers']
RID=json.loads((ROOT/'claim.json').read_text())['resource_id']
NAME=json.loads((ROOT/'claim.json').read_text())['identity']['tpu_name']
EID='qwen3-4b-base-deepscaler-sync-grpo-20260917'
def binding():
 i=Database().resource_observation_identity(RID)
 if i['tpu_name']!=NAME:raise RuntimeError('Selected TPU identity changed')
 n=ExactTpuReader().describe(i)
 if n.get('state')!='READY' or n.get('health')!='HEALTHY':raise RuntimeError('Selected TPU is not healthy READY')
 aliases=_known_host_aliases(n,WORKERS,Path('/home/rebecca/.ssh/google_compute_known_hosts'))
 return i,n,aliases

def ssh(command,worker=0,input=None,timeout=120):
 i,n,a=binding();ep=n['networkEndpoints'][worker];address=ep.get('accessConfig',{}).get('externalIp') or ep['ipAddress']
 args=['ssh','-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=/home/rebecca/.ssh/google_compute_known_hosts','-o','HostKeyAlias='+a[worker],'-o','ConnectTimeout=15','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','rebecca@'+address,command]
 p=subprocess.run(args,input=input,capture_output=True,text=True,timeout=timeout)
 if p.returncode:raise RuntimeError('SSH command failed: '+p.stderr[-1600:]+p.stdout[-1000:])
 return p.stdout

def put(path,raw,worker=0):
 import base64,hashlib
 q={'path':str(path),'payload':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()}
 code="import json,sys,base64,hashlib,pathlib,os; q=json.load(sys.stdin);p=pathlib.Path(q['path']);assert str(p).startswith('/home/rebecca/');assert p.resolve()==p;b=base64.b64decode(q['payload']);assert hashlib.sha256(b).hexdigest()==q['sha256'];p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.staging');t.write_bytes(b);os.chmod(t,0o600);t.replace(p);print(len(b))"
 return ssh('python3 -c '+shlex.quote(code),input=json.dumps(q),timeout=300,worker=worker)
