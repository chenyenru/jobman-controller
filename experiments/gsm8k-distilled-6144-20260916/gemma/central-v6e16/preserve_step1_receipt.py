import json,sys,shlex
from pathlib import Path
C=Path(__file__).resolve().parent;sys.path.insert(0,str(C.parent));from central16_transport import for_claim
a=json.loads((C/'claim.json').read_text())
code=r'''
import json,hashlib,time
from pathlib import Path
from google.cloud import storage
root=Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma/central-v6e16');run=RUN
prefix='afterpretraining/sft-gsm8k/gemma4-cot6144-central-v6e16/'+run+'/gemma4-cot6144-central-v6e16-smoke-r7/checkpoints'
b=storage.Client().bucket('rebecca_central1');b.reload(timeout=30);assert b.location.upper()=='US-CENTRAL1'
m=json.loads(b.blob(prefix+'/1/_CHECKPOINT_METADATA').download_as_bytes(timeout=60));assert m['commit_timestamp_nsecs']>m['init_timestamp_nsecs']
assert {'model_params','optimizer_state'}<=set(m['item_handlers'])
for item in ['model_params','optimizer_state']:
 t=json.loads(b.blob(prefix+'/1/'+item+'/_METADATA').download_as_bytes(timeout=60));assert t['tree_metadata']
recipe=json.loads((root/'recipe.json').read_text());data=json.loads((root/'data/manifest.json').read_text());rh=hashlib.sha256((root/'recipe.json').read_bytes()).hexdigest();meta=m['custom_metadata']
expected=dict(checkpoint_kind='full-model-and-optimizer',recipe_hash=rh,data_hash=data['train_jsonl_sha256'],optimizer_steps=1,consumed_microbatches=2)
assert recipe['gradient_accumulation_steps']==2
assert all(meta.get(k)==v for k,v in expected.items())
r=dict(checkpoint_dir='gs://rebecca_central1/'+prefix,optimizer_step=1,recipe_hash=rh,data_hash=data['train_jsonl_sha256'],run_id=run,format='native-orbax-shared-gcs',native_metadata=meta)
raw=json.dumps(r,sort_keys=True).encode();blob=b.blob(prefix+'/recovery-step-1.json')
if blob.exists(timeout=30):assert blob.download_as_bytes(timeout=30)==raw
else:blob.upload_from_string(raw,content_type='application/json',if_generation_match=0,timeout=60)
r.update(manifest_uri='gs://rebecca_central1/'+blob.name,manifest_sha256=hashlib.sha256(raw).hexdigest(),recorded_at=time.time(),native_commit_timestamp_nsecs=m['commit_timestamp_nsecs'])
print(json.dumps(r))
'''.replace('run=RUN','run='+repr(a['run_id']))
r=for_claim(a['run_id'],0).ssh('/home/rebecca/gemma4-cot6144-central-v6e16-runtime/venv/bin/python -c '+shlex.quote(code),timeout=180)
(C/'step1-recovery-receipt.json').write_text(json.dumps(json.loads(r),indent=2)+'\n');print('DURABLE_STEP1_RECEIPT_VERIFIED')
