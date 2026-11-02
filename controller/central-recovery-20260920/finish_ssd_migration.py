import json,subprocess,time
from pathlib import Path
import google.auth
from google.auth.transport.requests import AuthorizedSession
C=Path(__file__).parent
s=AuthorizedSession(google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])[0])
base='https://compute.googleapis.com/compute/v1/projects/vision-mix'
def run(args):
 print('EXEC',args,flush=True);subprocess.run(args,check=True)
def log(phase):
 print(phase,flush=True);p=C/'ssd-migration-status.json';p.write_text(json.dumps({'phase':phase,'at':time.time()}))
while True:
 r=s.get(base+'/global/snapshots/rebecca-relay-ssd-migration-20260920',timeout=45);r.raise_for_status();d=r.json();assert d['storageLocations']==['us-east5'] and '/zones/us-east5-a/' in d['sourceDisk']
 if d['status']=='READY':break
 log('SNAPSHOT_'+d['status']);time.sleep(30)
log('CREATING_SSD')
run(['gcloud','compute','disks','create','rebecca-checkpoint-relay-ssd-20260920','--project=vision-mix','--zone=us-east5-a','--type=pd-ssd','--source-snapshot=rebecca-relay-ssd-migration-20260920','--quiet'])
log('ATTACHING_SSD')
run(['gcloud','compute','instances','attach-disk','rebecca-us-east5-jobman-controller-2','--project=vision-mix','--zone=us-east5-a','--disk=rebecca-checkpoint-relay-ssd-20260920','--device-name=checkpoint-relay-ssd','--quiet'])
run(['sudo','-n','mkdir','-p','/mnt/checkpoint-relay-ssd'])
run(['sudo','-n','mount','/dev/disk/by-id/google-checkpoint-relay-ssd','/mnt/checkpoint-relay-ssd'])
for root in ['/home/rebecca/geo3k-parity-20260919','/home/rebecca/ngu-section5-20260916/east5-v6e32-20260919']:
 p=Path(root)/'hf-relay-spec.json';v=json.loads(p.read_text());assert v['region']=='us-east5';v['relay_directory']='/mnt/checkpoint-relay-ssd';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2));tmp.replace(p)
p=C/'config.json';v=json.loads(p.read_text());v['checkpoint_relays']['us-east5']['directory']='/mnt/checkpoint-relay-ssd';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2));tmp.replace(p)
log('STARTING_PUBLICATION')
run(['systemctl','--user','start','jobman-hf-relay-qwen3vl','jobman-hf-relay-deepscaler'])
log('PUBLICATION_RUNNING_ON_SSD')
