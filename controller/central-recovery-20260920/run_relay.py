import json,subprocess,sys,shlex,base64,urllib.request
from pathlib import Path
from hf_bridge import compute_region,write
spec_path=Path(sys.argv[1]);spec=json.loads(spec_path.read_text());cfg=json.loads(Path(sys.argv[2]).read_text());relay=cfg['checkpoint_relays'][spec['region']]
q=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/name',headers={'Metadata-Flavor':'Google'})
with urllib.request.urlopen(q,timeout=10) as response:local_name=response.read().decode()
if compute_region()==spec['region'] and relay['instance']==local_name:
 from hf_bridge import publish
 publish(spec)
else:
 from huggingface_hub import get_token
 assert relay['zone'].rsplit('-',1)[0]==spec['region']
 p=subprocess.run(['gcloud','compute','instances','describe',relay['instance'],'--project=vision-mix','--zone='+relay['zone'],'--format=json'],capture_output=True,text=True,check=True,timeout=60)
 node=json.loads(p.stdout);assert node['status']=='RUNNING' and node['name']==relay['instance']
 ip=node['networkInterfaces'][0]['accessConfigs'][0]['natIP']
 payload={'script':Path(__file__).with_name('hf_bridge.py').read_text(),'spec':spec,'token':get_token()};assert payload['token']
 code="""import json,sys,os,subprocess
from pathlib import Path
v=json.load(sys.stdin);root=Path('/home/rebecca/checkpoint-relay-runtime')/v['spec']['experiment_id']/str(v['spec']['step']);root.mkdir(parents=True,exist_ok=True)
script=root/'hf_bridge.py';script.write_text(v['script']);sp=root/'spec.json';v['spec']['receipt_output']=str(root/'receipt.json');sp.write_text(json.dumps(v['spec']))
py=root/'venv/bin/python'
if not (root/'venv/bin/pip').exists():
 subprocess.run(['python3','-m','venv',str(root/'venv')],check=True)
 subprocess.run([str(py),'-m','pip','install','huggingface_hub','google-cloud-storage'],check=True)
env=dict(os.environ,HF_TOKEN=v['token']);subprocess.run([str(py),str(script),'publish',str(sp)],env=env,check=True)
"""
 p=subprocess.run(['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new','-i','/home/rebecca/.ssh/google_compute_engine','rebecca@'+ip,'python3 -c '+shlex.quote(code)],input=json.dumps(payload),capture_output=True,text=True,timeout=14400)
 if p.returncode:raise RuntimeError('Source-region relay failed: '+p.stderr[-1500:])
 lines=[x for x in p.stdout.splitlines() if x.startswith('HF_RECOVERY=')];assert lines
 rec=json.loads(lines[-1].split('=',1)[1]);assert rec['source']==spec['source'] and rec['step']==spec['step'];write(spec['receipt_output'],rec)
