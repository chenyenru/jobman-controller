"""On-demand full-state publication on a configured source-region non-TPU VM."""
import json,sys,subprocess,shlex,re,hashlib
from pathlib import Path
R=Path(sys.argv[1]);C=Path(__file__).parent
q=json.loads((R/'regional-publication-needed.json').read_text());config=json.loads((C/'config.json').read_text());relay=config['checkpoint_relays'].get(q['source_region'])
if not relay:raise RuntimeError('No non-TPU publisher configured in source region '+q['source_region'])
from regional_bridge_dispatch import APPROVED
assert config.get('regional_publication_approval',{}).get('enabled')
assert (relay['instance'],relay['zone'])==APPROVED.get(q['source_region'])
assert relay['zone'].rsplit('-',1)[0]==q['source_region']
plan=json.loads((R/'plan.json').read_text());region=q['source_region'];bucket={'europe-west4':'rebecca_europe_west4','us-east5':'rebecca_east5','us-central1':'rebecca_central1'}[region]
source=q['source_output_uri'].rstrip('/')+'/'+plan['job_id']+'/checkpoints/actor'
assert source.startswith('gs://'+bucket+'/')
script=(R/'publish_checkpoint.py').read_text()
script=re.sub(r"assert zone.rsplit\('-',1\)\[0\]=='[^']+' and REPO==", "assert zone.rsplit('-',1)[0]=="+repr(region)+" and REPO==",script)
script=re.sub(r"b=storage.Client\(\).bucket\('[^']+'\);b.reload\(\);assert b.location.upper\(\)=='[^']+'", "b=storage.Client().bucket("+repr(bucket)+");b.reload();assert b.location.upper()=="+repr(region.upper()),script)
script=re.sub(r"assert uri.startswith\('gs://[^']+'\)","assert uri.startswith("+repr(source+'/')+")",script)
identifier=hashlib.sha256((source+'/'+str(q['step'])).encode()).hexdigest()[:16];unit='gemma-regional-publish-'+identifier
attempts=int((json.loads((R/'regional-bridge-dispatch.json').read_text()).get('attempts',0)) if (R/'regional-bridge-dispatch.json').exists() else 0)
remote='/home/rebecca/gemma-regional-publisher/'+identifier
from huggingface_hub import get_token
payload=dict(root=remote,unit=unit,script=script,token=get_token(),retry=attempts>0,config=dict(repo='dureduck/'+q['experiment_id'],step=q['step'],checkpoint_dir=source,resume_configuration={'job_id':plan['job_id'],'command':plan['command']}))
assert payload['token']
code='''import sys,json,pathlib,subprocess,os
q=json.load(sys.stdin);r=pathlib.Path(q['root']);r.mkdir(parents=True,exist_ok=True)
receipt=r/'receipt.json'
if receipt.exists():print(receipt.read_text());sys.exit(0)
u=q['unit'];state=subprocess.run(['systemctl','--user','show',u,'--property=ActiveState','--value'],capture_output=True,text=True).stdout.strip()
if state in ['active','activating']:print(json.dumps({'phase':'PUBLISHING'}));sys.exit(0)
if (r/'attempted').exists():
 if not q.get('retry'):raise RuntimeError('Source CPU publication failed; inspect '+str(r/'publish.log'))
 (r/'attempted').rename(r/'attempted.previous')
venv=r.parent/'venv'
if not (venv/'bin/python').exists():
 subprocess.run(['python3','-m','venv',str(venv)],check=True)
 subprocess.run([str(venv/'bin/pip'),'install','google-cloud-storage','huggingface_hub'],check=True,stdout=sys.stderr)
(r/'publish_checkpoint.py').write_text(q['script']);(r/'publication.json').write_text(json.dumps(q['config']))
f=r/'.hf-token';fd=os.open(f,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
with os.fdopen(fd,'w') as out:out.write(q['token'])
subprocess.run(['systemctl','--user','reset-failed',u],capture_output=True)
subprocess.run(['systemd-run','--user','--collect','--unit='+u,'--property=UMask=0077','--property=StandardOutput=append:'+str(r/'publish.log'),'--property=StandardError=append:'+str(r/'publish.log'),str(venv/'bin/python'),'-u',str(r/'publish_checkpoint.py')],check=True,stdout=sys.stderr)
(r/'attempted').touch();print(json.dumps({'phase':'PUBLISHING'}))
'''
p=subprocess.run(['gcloud','compute','ssh','rebecca@'+relay['instance'],'--project=vision-mix','--zone='+relay['zone'],'--quiet','--command=python3 -c '+shlex.quote(code)],input=json.dumps(payload),capture_output=True,text=True,timeout=300)
if p.returncode:raise RuntimeError(p.stderr[-1200:])
v=json.loads(p.stdout);(R/'regional-publication-status.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
