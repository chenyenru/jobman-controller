"""Verify the committed region-local, revision-pinned full-state HF import."""
import json,hashlib,re
from pathlib import Path
from urllib.parse import urlsplit
PREFIX='afterpretraining/gsm8k-synthetic-cot6144/hf-import-step2-20260918/'
REPO='dureduck/gemma-4-26b-a4b-gsm8k-synthetic-cot6144-step2-full-state'
def checkpoint_dir(path):
 r=json.loads(Path(path).read_text());rev=r.get('hf_revision','')
 if not re.fullmatch('[0-9a-f]{40}',rev):raise ValueError('Pinned HF revision required')
 wanted='gs://rebecca_east5/'+PREFIX+rev+'/native_checkpoint'
 if r.get('checkpoint_dir')!=wanted or r.get('checkpoint_step')!=2 or r.get('region')!='us-east5' or r.get('hf_repo')!=REPO or r.get('all_sha256_and_crc32c_verified') is not True:raise ValueError('Invalid full-state east5 import')
 return wanted

def verify_import(path,uri,recipe_hash,data_hash):
 from google.cloud import storage
 r=json.loads(Path(path).read_text());wanted=checkpoint_dir(path)
 if str(uri).rstrip('/')!=wanted:raise ValueError('Checkpoint path mismatch')
 meta=r['native_metadata']
 expected={'checkpoint_kind':'full-model-and-optimizer','recipe_hash':recipe_hash,'data_hash':data_hash,'optimizer_steps':2,'consumed_microbatches':4}
 if meta!=expected:raise ValueError('Optimizer/data progress mismatch')
 b=storage.Client().bucket('rebecca_east5');b.reload(timeout=30)
 if b.location.upper()!='US-EAST5':raise ValueError('Wrong destination region')
 prefix=PREFIX+r['hf_revision']+'/'
 committed=json.loads(b.blob(prefix+'IMPORT_COMMITTED.json').download_as_bytes(timeout=60))
 if committed!=r:raise ValueError('Import receipt differs from durable commit')
 raw=b.blob(prefix+'checkpoint-manifest.json').download_as_bytes(timeout=60)
 if hashlib.sha256(raw).hexdigest()!=r['source_manifest_sha256']:raise ValueError('HF manifest checksum mismatch')
 m=json.loads(raw)
 if m['native_metadata']!=expected or not m['training_resume_full_state'] or m['checkpoint_step']!=2:raise ValueError('HF checkpoint progress mismatch')
 rel='native_checkpoint/2/_CHECKPOINT_METADATA';entry=next(x for x in m['files'] if x['path']==rel)
 raw=b.blob(prefix+rel).download_as_bytes(timeout=60)
 if hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError('Native commit checksum mismatch')
 n=json.loads(raw)
 if n['custom_metadata']!=expected or n['commit_timestamp_nsecs']!=m['native_commit_timestamp_nsecs'] or not {'model_params','optimizer_state'}<=set(n['item_handlers']):raise ValueError('Native full-state commit mismatch')
 return r
