import json,subprocess,concurrent.futures,sys
from pathlib import Path
from jobman.board_probe import _known_host_aliases
N=json.load(open('/tmp/eval-fleet-current.json'))
def ssh(n,w=0):
 a=_known_host_aliases(n,len(n['networkEndpoints']),Path('/home/rebecca/.ssh/google_compute_known_hosts'))[w];e=n['networkEndpoints'][w];ip=e.get('accessConfig',{}).get('externalIp') or e['ipAddress']
 return ['ssh','-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=/home/rebecca/.ssh/google_compute_known_hosts','-o','HostKeyAlias='+a,'-o','ConnectTimeout=15','rebecca@'+ip]
def probe(n):
 try:return _probe(n)
 except Exception as e:return dict(name=n['name'].split('/')[-1],error=str(e),idle=False)
def _probe(n):
 p=subprocess.run(ssh(n)+["python3 - <<'PY2'\nimport glob,subprocess,json,pathlib\nd=glob.glob('/dev/vfio/[0-9]*');p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True,text=True);print(json.dumps(dict(devices=len(d),rc=p.returncode,pids=p.stdout,stderr=p.stderr,rlvr_runtime=pathlib.Path('/home/rebecca/grpo-gsm8k-runtime/venv/bin/python').exists(),eval_runtime=pathlib.Path('/home/rebecca/gemma4-cot6144-eval-runtime/venv/bin/python').exists())))\nPY2"],capture_output=True,text=True,timeout=30)
 return dict(name=n['name'].split('/')[-1],type=n['acceleratorType'],rc=p.returncode,output=p.stdout,error=p.stderr[-500:])
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
  results=list(ex.map(probe,[n for n in N if n['state']=='READY']))
 Path('/home/rebecca/gemma4-eval-minishards-20260919/fleet-evidence.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
