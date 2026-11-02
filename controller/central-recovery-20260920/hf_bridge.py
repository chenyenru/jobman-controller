"""Public full-state transport. Only source-region CPU compute reads GCS payloads."""
import argparse,base64,hashlib,json,os,re,shutil,tarfile,urllib.request
from pathlib import Path
ZONES={'us-east5-b':'rebecca_east5','europe-west4-a':'rebecca_europe_west4','us-central1-b':'rebecca_central1'}

def compute_region():
 q=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
 with urllib.request.urlopen(q,timeout=10) as r:return r.read().decode().split('/')[-1].rsplit('-',1)[0]

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()

def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)

def safe_members(members,step):
 for m in members:
  p=Path(m.name)
  if p.is_absolute() or '..' in p.parts or not p.parts or p.parts[0]!=str(step) or not (m.isfile() or m.isdir()):raise ValueError('Unsafe checkpoint archive entry')

def existing(api,repo,step,source):
 from huggingface_hub import hf_hub_download
 from huggingface_hub.errors import EntryNotFoundError,RepositoryNotFoundError
 name=f'recovery/step-{step:06d}/full-state.tar'
 try:
  info=api.repo_info(repo);assert not info.private,'Recovery repository must be public'
  files=api.get_paths_info(repo,[name,name+'.json'],revision=info.sha)
  if len(files)!=2:return None
  rec=json.loads(Path(hf_hub_download(repo,name+'.json',revision=info.sha)).read_text())
  if rec['source']!=source:raise ValueError('Published checkpoint source identity mismatch')
  payload=next(f for f in files if f.path==name)
  assert payload.lfs and payload.lfs.sha256==rec['sha256'] and payload.size==rec['bytes']
  return dict(rec,repo=repo,revision=info.sha,path=name)
 except (EntryNotFoundError,RepositoryNotFoundError):return None

def publish(spec):
 def progress(phase,**fields):
  import time
  print(json.dumps(dict(phase=phase,step=spec['step'],at=time.time(),**fields)),flush=True)
 progress('CHECKING_HF')
 from huggingface_hub import HfApi,CommitOperationAdd
 from google.cloud import storage
 api=HfApi();repo=spec['repo'];assert api.whoami()['name']==repo.split('/')[0]
 old=existing(api,repo,spec['step'],spec['source'])
 if old:
  write(Path(spec['receipt_output']),old);return old
 # Source CPU identity and bucket metadata must agree BEFORE any payload read.
 assert not Path('/dev/vfio/0').exists(),'GCS relay must run on non-TPU compute'
 bucket=storage.Client(project='vision-mix').get_bucket(spec['bucket'])
 assert bucket.location_type.lower()=='region'
 assert bucket.location.lower()==compute_region()==spec['region'],'Cross-region bucket transfer refused'
 root=Path(spec['relay_directory'])/spec['experiment_id']/str(spec['step']);root.mkdir(parents=True,exist_ok=True)
 archive=root/'full-state.tar'
 if spec['kind']=='archive':
  progress('VERIFYING_ARCHIVE')
  rec=spec['receipt'];blob=bucket.blob(rec['object'],generation=int(rec['generation']));blob.reload()
  assert blob.size==rec['bytes'] and blob.metadata['sha256']==rec['sha256']
  if not archive.exists() or digest(archive)!=rec['sha256']:
   assert shutil.disk_usage(root).free>rec['bytes']+1024**3
   part=archive.with_suffix('.partial');blob.download_to_filename(str(part),checksum='crc32c',timeout=1800);assert digest(part)==rec['sha256'];part.replace(archive)
 else:
  # An explicit immutable object manifest is required; no bucket listings in recovery.
  manifest=spec.get('manifest')
  if manifest is None:
   from google.api_core.exceptions import NotFound
   marker=bucket.blob(spec['prefix']+'/PUBLICATION_MANIFEST.json')
   try:manifest=json.loads(marker.download_as_bytes())
   except NotFound:
    prefix=spec['prefix']
    files=[{'path':o.name[len(prefix)+1:],'generation':str(o.generation),'size':o.size,'crc32c':o.crc32c} for o in bucket.list_blobs(prefix=prefix+'/') if not o.name.endswith('/') and o.name[len(prefix)+1:].split('/')[0] in {'weights','training','COMMITTED.json'}]
    assert any(f['path']=='training/_METADATA' for f in files) and any(f['path']=='weights/_METADATA' for f in files)
    manifest={'optimizer_step':spec['step'],'files':files,'full_optimizer_and_data_state':True}
    marker.upload_from_string(json.dumps(manifest),if_generation_match=0,content_type='application/json')
  assert manifest['full_optimizer_and_data_state']
  total=sum(f['size'] for f in manifest['files'])
  folder=root/str(spec['step']);folder.mkdir(exist_ok=True)
  missing=sum(f['size'] for f in manifest['files'] if not (folder/f['path']).is_file() or (folder/f['path']).stat().st_size!=f['size'])
  assert shutil.disk_usage(root).free+ (archive.stat().st_size if archive.exists() else 0)>total+missing+1024**3
  checked=0
  for f in manifest['files']:
   p=Path(f['path']);assert not p.is_absolute() and '..' not in p.parts and p.parts[0] in {'weights','training','COMMITTED.json'}
   target=folder/p;target.parent.mkdir(parents=True,exist_ok=True)
   blob=bucket.blob(spec['prefix']+'/'+f['path'],generation=int(f['generation']))
   valid=False
   if target.is_file() and target.stat().st_size==f['size']:
    import google_crc32c
    crc=google_crc32c.Checksum()
    with target.open('rb') as src:
     for chunk in iter(lambda:src.read(8*1024**2),b''):crc.update(chunk)
    valid=base64.b64encode(crc.digest()).decode()==f['crc32c']
   if not valid:blob.download_to_filename(str(target),if_generation_match=int(f['generation']),checksum='crc32c',timeout=1800)
   assert target.stat().st_size==f['size']
   checked+=f['size'];progress('VERIFYING_NATIVE_FILES',bytes=checked,total=total)
  progress('PACKAGING',bytes=total)
  with tarfile.open(archive,'w') as tar:tar.add(folder,arcname=str(spec['step']))
 progress('VALIDATING_ARCHIVE')
 with tarfile.open(archive) as tar:safe_members(tar.getmembers(),spec['step'])
 progress('HASHING_ARCHIVE')
 rec={'schema':1,'step':spec['step'],'source':spec['source'],'sha256':digest(archive),'bytes':archive.stat().st_size,'kind':spec['kind'],'restore_verified':False,'checkpoint':spec.get('receipt',spec.get('committed'))}
 api.create_repo(repo,repo_type='model',private=False,exist_ok=True);info=api.repo_info(repo);assert not info.private
 name=f"recovery/step-{spec['step']:06d}/full-state.tar"
 progress('UPLOADING_TO_HF',bytes=rec['bytes'])
 api.create_commit(repo,operations=[CommitOperationAdd(name,str(archive)),CommitOperationAdd(name+'.json',json.dumps(rec).encode())],parent_commit=info.sha,commit_message=f"Full resumable state at step {spec['step']} for regional recovery")
 progress('VERIFYING_HF_COMMIT')
 result=existing(api,repo,spec['step'],spec['source']);assert result
 write(Path(spec['receipt_output']),result)
 progress('PUBLISHED',revision=result['revision'])
 # Generated CPU relay files are transient; immutable HF and GCS remain.
 assert root.parent.name==spec['experiment_id'] and root.name==str(spec['step'])
 shutil.rmtree(root)
 return result

def restore(receipt,directory):
 import fcntl,tempfile,time
 from huggingface_hub import hf_hub_url
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
 assert re.fullmatch('[a-f0-9]{40}',receipt['revision'])
 target=directory/str(receipt['step'])
 identity={k:receipt[k] for k in ['repo','revision','path','sha256','bytes','step']}
 with (directory/'.restore.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if target.exists():
   marker=target/'.hf-restore-verified.json'
   if marker.exists() and json.loads(marker.read_text())==identity:return receipt
   raise ValueError('Existing checkpoint lacks matching verified restore receipt; retain for diagnosis')
  required=receipt['bytes']+1024**3
  free=shutil.disk_usage(directory).free
  if free<required:raise RuntimeError(f'INSUFFICIENT_RESTORE_STORAGE free={free} required={required}; streamed uncompressed archive plus 1GiB reserve')
  staging=Path(tempfile.mkdtemp(prefix='.restore-'+str(receipt['step'])+'-',dir=directory))
  class HashedReader:
   def __init__(self,source):self.source=source;self.hash=hashlib.sha256();self.count=0;self.last=0
   def read(self,n=-1):
    b=self.source.read(n);self.hash.update(b);self.count+=len(b)
    if self.count>receipt['bytes']:raise ValueError('Archive exceeds pinned byte count')
    if time.time()-self.last>30:
     write(directory/'restore-progress.json',dict(phase='STREAMING_VERIFIED_STAGING',bytes=self.count,total=receipt['bytes'],at=time.time()));self.last=time.time()
    return b
  try:
   url=hf_hub_url(receipt['repo'],receipt['path'],revision=receipt['revision'])
   with urllib.request.urlopen(url,timeout=120) as response:
    reader=HashedReader(response);expanded=0
    with tarfile.open(fileobj=reader,mode='r|') as tar:
     for member in tar:
      safe_members([member],receipt['step']);expanded+=member.size
      if expanded>receipt['bytes']:raise ValueError('Expanded size exceeds uncompressed archive budget')
      tar.extract(member,staging,filter='data')
    while reader.read(8*1024**2):pass
    if reader.count!=receipt['bytes'] or reader.hash.hexdigest()!=receipt['sha256']:raise ValueError('Checkpoint archive byte count or SHA256 mismatch')
   candidate=staging/str(receipt['step'])
   if not candidate.is_dir():raise ValueError('Archive has no checkpoint directory')
   write(candidate/'.hf-restore-verified.json',identity)
   candidate.rename(target)
   write(directory/'restore-progress.json',dict(phase='RESTORED_INTEGRITY_VERIFIED',bytes=reader.count,total=receipt['bytes'],at=time.time()))
  finally:
   # Only this invocation's private temporary extraction; never a committed checkpoint.
   shutil.rmtree(staging)
 return receipt

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['publish','restore']);p.add_argument('spec');p.add_argument('--directory');a=p.parse_args();s=json.loads(Path(a.spec).read_text())
 result=publish(s) if a.action=='publish' else restore(s,a.directory)
 print('HF_RECOVERY='+json.dumps(result),flush=True)
