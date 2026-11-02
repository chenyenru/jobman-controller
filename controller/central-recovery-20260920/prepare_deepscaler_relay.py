"""Create an immutable export manifest for the exact known committed snapshot."""
from pathlib import Path
import json
from google.cloud import storage
from google.api_core.exceptions import NotFound
from hf_bridge import compute_region,write
R=Path('/home/rebecca/ngu-section5-20260916/east5-v6e32-20260919')
s=json.loads((R/'imported.json').read_text());b=storage.Client().get_bucket(s['bucket']);assert b.location.lower()==compute_region() and b.location_type.lower()=='region'
prefix=s['training'].split('/'+b.name+'/',1)[1].rsplit('/',1)[0]
committed=json.loads(b.blob(prefix+'/COMMITTED.json').download_as_bytes());assert committed['step']==s['step']
marker=b.blob(prefix+'/PUBLICATION_MANIFEST.json')
try:manifest=json.loads(marker.download_as_bytes())
except NotFound:
 # One-time bounded export inventory of this exact known checkpoint, retained forever.
 files=[{'path':o.name[len(prefix)+1:],'generation':str(o.generation),'size':o.size,'crc32c':o.crc32c} for o in b.list_blobs(prefix=prefix+'/') if not o.name.endswith('/') and o.name[len(prefix)+1:].split('/')[0] in {'weights','training','COMMITTED.json'}]
 assert any(f['path']=='training/_METADATA' for f in files) and any(f['path']=='weights/_METADATA' for f in files)
 manifest={'optimizer_step':s['step'],'protocol_hash':committed['protocol_hash'],'files':files,'full_optimizer_and_data_state':True}
 marker.upload_from_string(json.dumps(manifest),if_generation_match=0,content_type='application/json')
spec={'kind':'native','experiment_id':'qwen3-4b-base-deepscaler-sync-grpo-20260917','repo':'dureduck/qwen3-4b-base-deepscaler-sync-grpo-20260917','step':s['step'],'bucket':b.name,'region':b.location.lower(),'prefix':prefix,'source':{'committed_uri':s['source_committed_uri'],'step':s['step'],'protocol_hash':committed['protocol_hash']},'committed':committed,'manifest':manifest,'relay_directory':'/mnt/checkpoint-relay','receipt_output':str(R/'hf-recovery.json')}
write(R/'hf-relay-spec.json',spec)
print('Manifest files',len(manifest['files']),'bytes',sum(f['size'] for f in manifest['files']))
