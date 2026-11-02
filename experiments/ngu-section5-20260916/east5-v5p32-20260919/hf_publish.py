from common import *
import sys,fcntl,concurrent.futures,shutil
from google.cloud import storage
from google.api_core.exceptions import NotFound,PreconditionFailed
from huggingface_hub import HfApi

def main(step):
 lock=(R/'hf-publish.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 claim=json.loads((R/'claim.json').read_text());prefix='ngu-sync-grpo/multihost-20260919/'+claim['run_id']+f'/step-{step:05d}'
 zone=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'}),timeout=10).read().decode().split('/')[-1];assert zone=='us-east5-a'
 b=storage.Client(project='vision-mix').get_bucket('rebecca_east5');assert b.location.upper()=='US-EAST5'
 record=b.blob(prefix+'/HF_PUBLISHED.json')
 if record.exists(timeout=30):return
 committed=json.loads(b.blob(prefix+'/COMMITTED.json').download_as_bytes(timeout=30));assert committed['step']==step and committed['run_id']==claim['run_id']
 manifest_blob=b.blob(prefix+'/PUBLICATION_MANIFEST.json')
 try:manifest=json.loads(manifest_blob.download_as_bytes(timeout=30))
 except NotFound:
  # One inventory of this newly committed immutable native checkpoint, cached
  # forever as its publication manifest; never a recurring checkpoint search.
  entries=[dict(path=o.name[len(prefix)+1:],generation=int(o.generation),size=int(o.size),crc32c=o.crc32c) for o in b.list_blobs(prefix=prefix+'/') if o.name[len(prefix)+1:].split('/')[0] in {'weights','training','COMMITTED.json'}]
  assert entries and any(e['path']=='training/_METADATA' for e in entries) and any(e['path']=='weights/_METADATA' for e in entries)
  manifest=dict(optimizer_step=step,protocol_hash=config()['protocol_hash'],files=entries,full_optimizer_and_data_state=True)
  manifest_blob.upload_from_string(json.dumps(manifest,sort_keys=True),if_generation_match=0,content_type='application/json',timeout=60)
 # GCS directory markers are not checkpoint files. Older cached manifests
 # may include them; remove only empty local files created from those markers.
 markers=[f for f in manifest['files'] if f['path'].endswith('/')]
 assert all(f['size']==0 for f in markers)
 manifest['files']=[f for f in manifest['files'] if not f['path'].endswith('/')]
 stage=R/f'hf-stage-{step:05d}';stage.mkdir(exist_ok=True)
 for f in sorted(markers,key=lambda f:len(f['path'])):
  marker=stage/f['path'].rstrip('/')
  if marker.is_file():
   assert marker.stat().st_size==0
   marker.unlink()
 def download(f):
  p=stage/f['path'];p.parent.mkdir(parents=True,exist_ok=True)
  blob=b.blob(prefix+'/'+f['path'],generation=f['generation']);blob.download_to_filename(str(p),checksum='crc32c',if_generation_match=f['generation'],timeout=900)
  assert p.stat().st_size==f['size']
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(download,manifest['files']))
 save(stage/'manifest.json',manifest);save(stage/'protocol.json',config())
 (stage/'README.md').write_text('# Qwen3-4B DeepScaleR GRPO full-state checkpoint\n\nNative Orbax weights and FP32 optimizer/master state. COMMITTED.json records the optimizer step and deterministic dataset cursor; protocol.json pins the recipe. Restore both training and weights using the compatible MaxText/Flax runtime.\n')
 api=HfApi(token=(R/'hf-token').read_text().strip());account=api.whoami()['name'];repo=account+'/qwen3-4b-base-deepscaler-sync-grpo-20260917'
 api.create_repo(repo,repo_type='model',private=False,exist_ok=True);assert not api.repo_info(repo).private
 result=api.upload_folder(repo_id=repo,folder_path=stage,path_in_repo=f'checkpoints/step-{step:05d}',commit_message=f'Full training state at optimizer step {step}')
 assert api.repo_info(repo,revision=result.oid).sha==result.oid
 receipt=dict(repo_id=repo,revision=result.oid,optimizer_step=step,path=f'checkpoints/step-{step:05d}',at=time.time(),restore_verified=False)
 record.upload_from_string(json.dumps(receipt,sort_keys=True),if_generation_match=0,content_type='application/json',timeout=60);save(R/'hf-latest.json',receipt)
 shutil.rmtree(stage);print('PUBLIC_FULL_STATE_COMMITTED',repo,step,flush=True)
if __name__=='__main__':
 try:main(int(sys.argv[1]))
 except BaseException as e:save(R/'hf-error.json',dict(at=time.time(),error=str(e),step=int(sys.argv[1])));raise
