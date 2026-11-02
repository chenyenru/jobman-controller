"""Publish one committed native RLVR checkpoint, excluding credentials and source data."""
import json,hashlib,pickle,os,time,concurrent.futures,urllib.request
from pathlib import Path
from google.cloud import storage
from huggingface_hub import HfApi,CommitOperationAdd
R=Path(__file__).parent;Q=json.loads((R/'publication.json').read_text());STEP=Q['step'];REPO=Q['repo']
def atomic(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def status(phase,**kw):atomic(R/'status.json',dict(phase=phase,step=STEP,updated_at=time.time(),**kw))
def main():
 zone=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})).read().decode().split('/')[-1]
 assert zone.rsplit('-',1)[0]=='us-central1' and REPO=='dureduck/gemma4-26b-a4b-gsm8k-grpo-stopturn4096-fp32-20261001'
 b=storage.Client().bucket('rebecca_central1');b.reload();assert b.location.upper()=='US-CENTRAL1'
 uri=Q['checkpoint_dir'].rstrip('/')+'/'+str(STEP);assert uri.startswith('gs://rebecca_central1/afterpretraining/grpo-gsm8k/gemma4-grpo-stopturn4096-fp32-smoke-c1-20261001-r1/')
 prefix=uri.split('/',3)[3]+'/';mblob=b.blob(prefix+'_CHECKPOINT_METADATA');metadata=json.loads(mblob.download_as_bytes());assert metadata.get('commit_timestamp_nsecs') and {'model_params','optimizer_state'}<=set(metadata.get('item_handlers',{}))
 def reject_secrets(v):
  if isinstance(v,dict):
   for k,x in v.items():
    if k.lower() in {'hf_token','hf_access_token','wandb_api_key','api_key','password','client_secret','access_token'} and x:raise ValueError('Credential field in native metadata')
    reject_secrets(x)
  elif isinstance(v,list):
   for x in v:reject_secrets(x)
 reject_secrets(metadata)
 api=HfApi(token=(R/'.hf-token').read_text().strip());assert api.whoami()['name']=='dureduck';api.create_repo(REPO,repo_type='model',private=False,exist_ok=True);assert not api.model_info(REPO).private
 inventory=R/'inventory.json'
 if not inventory.exists():
  rows=[dict(name=x.name,size=x.size,generation=x.generation,crc32c=x.crc32c) for x in b.list_blobs(prefix=prefix) if not x.name.endswith('/')]
  assert rows and all(x['name'][len(prefix):].split('/')[0] in set(metadata['item_handlers'])|{'_CHECKPOINT_METADATA','commit_success.txt'} for x in rows)
  atomic(inventory,rows)
 rows=json.loads(inventory.read_text());assert rows and all(x['name'].startswith(prefix) and x['name'][len(prefix):].split('/')[0] in set(metadata['item_handlers'])|{'_CHECKPOINT_METADATA','commit_success.txt'} for x in rows)
 p=R/'operations.pickle'
 if p.exists():
  with p.open('rb') as f:ops,entries=pickle.load(f)
 else:ops,entries=[],[]
 done={x['gcs_name'] for x in entries};pending=[x for x in rows if x['name'] not in done];stage=R/'staging';stage.mkdir(exist_ok=True)
 def download(x):
  rel=x['name'][len(prefix):];assert '..' not in Path(rel).parts
  f=stage/rel;f.parent.mkdir(parents=True,exist_ok=True)
  if not f.exists() or f.stat().st_size!=x['size']:
   tmp=f.with_suffix('.part');b.blob(x['name'],generation=int(x['generation'])).download_to_filename(str(tmp),if_generation_match=int(x['generation']),checksum='crc32c',timeout=300);tmp.replace(f)
  op=CommitOperationAdd(f'checkpoints/v6e-32/{STEP}/'+rel,f.read_bytes() if f.stat().st_size<1024**2 else f)
  return f,op,dict(path=op.path_in_repo,gcs_name=x['name'],generation=x['generation'],bytes=x['size'],crc32c=x['crc32c'],sha256=op.upload_info.sha256.hex())
 for start in range(0,len(pending),4):
  status('UPLOADING',objects=len(entries),total_objects=len(rows),bytes=sum(x['bytes'] for x in entries))
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:batch=list(pool.map(download,pending[start:start+4]))
  api.preupload_lfs_files(REPO,additions=[x[1] for x in batch],num_threads=2,free_memory=True)
  for f,op,entry in batch:
   if op._upload_mode=='regular' and not isinstance(op.path_or_fileobj,bytes):op.path_or_fileobj=f.read_bytes()
  ops.extend(x[1] for x in batch);entries.extend(x[2] for x in batch);tmp=p.with_suffix('.tmp')
  with tmp.open('wb') as f:pickle.dump((ops,entries),f)
  tmp.replace(p)
  for f,op,entry in batch:
   assert op._upload_mode=='regular' or op._is_uploaded;f.unlink()
 manifest=dict(schema=1,experiment=REPO.split('/')[1],checkpoint_step=STEP,checkpoint=uri,metadata=metadata,metadata_generation=mblob.generation,files=entries,restore_verified=False,format='Native Orbax model and optimizer state',resume_configuration=Q['resume_configuration'])
 reject_secrets(manifest['resume_configuration'])
 readme='---\nbase_model: google/gemma-4-26B-A4B\n---\n# Gemma 4 GSM8K base-start RLVR, end-of-turn stopping, 4096 context\n\nFull native Orbax training checkpoints. Each version includes model parameters, optimizer state, native metadata, and a resume manifest. Checkpoint upload integrity is distinct from restore verification.\n'
 extras=[CommitOperationAdd(f'checkpoints/v6e-32/{STEP}/publication-manifest.json',json.dumps(manifest,indent=2).encode()),CommitOperationAdd('README.md',readme.encode())]
 status('COMMITTING');commit=api.create_commit(REPO,operations=ops+extras,commit_message=f'Publish full RLVR checkpoint {STEP}',parent_commit=api.model_info(REPO).sha)
 for start in range(0,len(entries),50):
  part=entries[start:start+50];info={x.path:x for x in api.get_paths_info(REPO,[x['path'] for x in part],revision=commit.oid)}
  for x in part:
   v=info[x['path']];assert v.size==x['bytes']
   if v.lfs:assert v.lfs.sha256==x['sha256']
   else:
    op=next(o for o in ops if o.path_in_repo==x['path']);raw=op.path_or_fileobj;assert isinstance(raw,bytes);assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==v.blob_id
 api.create_tag(REPO,tag=f'v6e-32-checkpoint-{STEP}',revision=commit.oid,exist_ok=True)
 receipt=dict(repo=REPO,step=STEP,revision=commit.oid,integrity_verified=True,restore_verified=False,files=len(entries),bytes=sum(x['bytes'] for x in entries),url=f'https://huggingface.co/{REPO}/tree/v6e-32-checkpoint-{STEP}/checkpoints/v6e-32/{STEP}',finished_at=time.time());atomic(R/'receipt.json',receipt);status('COMPLETE',receipt=receipt);(R/'.hf-token').unlink(missing_ok=True)
if __name__=='__main__':
 try:main()
 except Exception as e:status('FAILED',error=repr(e)[:1500]);raise
