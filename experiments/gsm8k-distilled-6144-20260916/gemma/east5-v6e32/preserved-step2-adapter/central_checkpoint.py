"""Native shared-GCS SFT smoke checkpoints on the exact central topology."""
import hashlib,json,os,time
from urllib.parse import urlsplit
from pathlib import Path
BUCKET='rebecca_east5'
PREFIX='afterpretraining/gsm8k-synthetic-cot6144/hf-import-step2-20260918/'
def validate_path(uri):
 p=urlsplit(str(uri))
 if p.scheme!='gs' or p.netloc!=BUCKET or not p.path.lstrip('/').startswith(PREFIX) or '..' in p.path.split('/'):
  raise ValueError('SFT shared checkpoint must stay in its central regional prefix')
 return p.path.lstrip('/').rstrip('/')
def native_metadata(manager,step):
 if not hasattr(manager,'_checkpointer'):raise ValueError('Unverified native checkpoint API')
 m=manager._checkpointer.checkpointables_metadata(step)
 if not {'model_params','optimizer_state'}<=set(m.metadata):raise ValueError('Full native optimizer checkpoint missing')
 return m.custom_metadata

def publish(manager,uri,step,recipe_hash,data_hash,root,run_id):
 import jax
 from jax.experimental import multihost_utils
 from google.cloud import storage
 prefix=validate_path(uri);uri="gs://"+BUCKET+"/"+prefix
 if jax.process_count()!=8 or jax.device_count()!=32:raise ValueError('Eight-worker/32-device checkpoint required')
 metadata=native_metadata(manager,step)
 expected=dict(checkpoint_kind='full-model-and-optimizer',recipe_hash=recipe_hash,data_hash=data_hash,optimizer_steps=step,consumed_microbatches=step*json.loads((Path(root)/'recipe.json').read_text())['gradient_accumulation_steps'])
 for k,v in expected.items():
  if metadata.get(k)!=v:raise ValueError('Native checkpoint metadata mismatch: '+k)
 # The trainer closes its manager before returning; do not save after close.
 multihost_utils.sync_global_devices('central-sft-checkpoint-closed-'+str(step))
 receipt=dict(checkpoint_dir=str(uri),optimizer_step=step,recipe_hash=recipe_hash,data_hash=data_hash,run_id=run_id,format='native-orbax-shared-gcs',native_metadata=metadata)
 if jax.process_index()==0:
  b=storage.Client().bucket(BUCKET);b.reload(timeout=30)
  if b.location.upper()!='US-EAST5':raise ValueError('Checkpoint bucket region changed')
  # All native workers have closed writes; record immutable recovery binding.
  raw=json.dumps(receipt,sort_keys=True).encode();blob=b.blob(prefix+'/recovery-step-'+str(step)+'.json')
  blob.upload_from_string(raw,content_type='application/json',if_generation_match=0,timeout=60)
  receipt.update(manifest_uri='gs://'+BUCKET+'/'+blob.name,manifest_sha256=hashlib.sha256(raw).hexdigest(),recorded_at=time.time())
  (Path(root)/'checkpoint-index.json').write_text(json.dumps(receipt,indent=2)+'\n')
 multihost_utils.sync_global_devices('central-sft-recovery-receipt-'+str(step))
 return receipt

def verify_restore(receipt_path,uri,step,recipe_hash,data_hash,run_id):
 from google.cloud import storage
 if step == 2:
  from hf_restore import verify_import
  return verify_import(receipt_path,uri,recipe_hash,data_hash)
 prefix=validate_path(uri);uri="gs://"+BUCKET+"/"+prefix;r=json.loads(Path(receipt_path).read_text())
 expected=dict(checkpoint_dir=str(uri),optimizer_step=step,recipe_hash=recipe_hash,data_hash=data_hash,run_id=run_id,format='native-orbax-shared-gcs')
 for k,v in expected.items():
  if r.get(k)!=v:raise ValueError('Restore receipt mismatch: '+k)
 wanted='gs://'+BUCKET+'/'+prefix+'/recovery-step-'+str(step)+'.json'
 if r.get('manifest_uri')!=wanted:raise ValueError('Restore manifest path mismatch')
 b=storage.Client().bucket(BUCKET);b.reload(timeout=30)
 if b.location.upper()!='US-EAST5':raise ValueError('Restore bucket locality changed')
 raw=b.blob(prefix+'/recovery-step-'+str(step)+'.json').download_as_bytes(timeout=60)
 if hashlib.sha256(raw).hexdigest()!=r.get('manifest_sha256'):raise ValueError('Restore receipt checksum mismatch')
 committed=json.loads(raw)
 for k,v in expected.items():
  if committed.get(k)!=v:raise ValueError('Committed restore binding mismatch')
 return committed
