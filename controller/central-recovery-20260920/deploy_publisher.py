import json,subprocess,shlex
from pathlib import Path
from huggingface_hub import get_token
C=Path(__file__).parent
items=[('/home/rebecca/geo3k-parity-20260919','qwen3vl'),('/home/rebecca/ngu-section5-20260916/east5-v6e32-20260919','deepscaler')]
code="""import sys,json,pathlib,os,subprocess
v=json.load(sys.stdin)
for w in v['workloads']:
 r=pathlib.Path('/home/rebecca/checkpoint-publisher')/w['kind'];r.mkdir(parents=True,exist_ok=True)
 (r/'hf_bridge.py').write_text(v['script']);s=w['spec'];assert s['region']=='us-east5';s['relay_directory']='/mnt/checkpoint-relay';s['receipt_output']=str(r/'receipt.json');(r/'spec.json').write_text(json.dumps(s))
 f=r/'secret.env';fd=os.open(f,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
 with os.fdopen(fd,'w') as out:out.write('HF_TOKEN='+v['token']+'\\n')
 cmd=['sudo','-n','systemd-run','--collect','--unit=checkpoint-publish-'+w['kind'],'--uid=rebecca','--property=UMask=0077','--property=EnvironmentFile='+str(f),'--property=StandardOutput=append:'+str(r/'publish.log'),'--property=StandardError=append:'+str(r/'publish.log'),'/home/rebecca/checkpoint-publisher/venv/bin/python','-u',str(r/'hf_bridge.py'),'publish',str(r/'spec.json')]
 _unit=next(x.split('=',1)[1] for x in cmd if x.startswith('--unit='))
 subprocess.run((['sudo','-n'] if 'sudo' in cmd else [])+['systemctl']+(['--user'] if '--user' in cmd else [])+['reset-failed',_unit],capture_output=True,text=True)
 subprocess.run(cmd,check=True)
print('BOTH_PUBLISHERS_STARTED')
"""
payload={'script':(C/'hf_bridge.py').read_text(),'token':get_token(),'workloads':[{'kind':kind,'spec':json.loads((Path(root)/'hf-relay-spec.json').read_text())} for root,kind in items]};assert payload['token']
p=subprocess.run(['gcloud','compute','ssh','rebecca@rebecca-checkpoint-publisher-east5-20260920','--project=vision-mix','--zone=us-east5-a','--quiet','--command=python3 -c '+shlex.quote(code)],input=json.dumps(payload),text=True,capture_output=True,timeout=120)
print(p.stdout);print(p.stderr[-1000:]);p.check_returncode()
