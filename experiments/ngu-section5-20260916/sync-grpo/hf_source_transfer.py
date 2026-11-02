"""Source-region full-state publication through the explicitly approved public HF route."""
import base64,fcntl,hashlib,json,os,tarfile,time,traceback
from pathlib import Path
from urllib.request import Request,urlopen
from google.cloud import storage
from huggingface_hub import HfApi
ROOT=Path('/home/rebecca/deepscaler-hf-transfer')
REPO='dureduck/qwen3-4b-base-deepscaler-step19-20260918'
def atomic(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def phase(name,**kw):
 atomic(ROOT/'transfer-status.json',dict(phase=name,at=time.time(),**kw));print(name,kw,flush=True)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 with (ROOT/'transfer.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (ROOT/'hf-receipt.json').exists():raise ValueError('Existing completed transfer; do not republish')
  req=Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
  with urlopen(req,timeout=10) as response:zone=response.read().decode().split('/')[-1]
  if zone!='europe-west4-a':raise ValueError('Upload must execute in source region')
  receipt=json.loads((ROOT/'receipt.json').read_text());client=storage.Client();bucket=client.bucket('rebecca_europe_west4');bucket.reload(timeout=30)
  if bucket.location.upper()!='EUROPE-WEST4':raise ValueError('Source bucket locality changed')
  prefix='ngu-sync-grpo/qwen3-4b-base-deepscaler-sync-grpo-20260917/step-00019'
  raw=bucket.blob(prefix+'/COMMITTED.json').download_as_bytes(timeout=60)
  from replacement_manifest import validate
  manifest=validate(raw,receipt,receipt['protocol_hash'])
  dest=ROOT/'checkpoint';dest.mkdir(exist_ok=True);records=[]
  for index,item in enumerate(manifest['files']):
   path=dest/item['path'];path.parent.mkdir(parents=True,exist_ok=True)
   if path.resolve()!=path:raise ValueError('Noncanonical checkpoint destination')
   phase('DOWNLOADING_FULL_STATE',file=item['path'],completed_files=index,total_files=len(manifest['files']))
   blob=bucket.blob(prefix+'/'+item['path'],generation=item['generation']);blob.reload(timeout=30)
   if blob.size!=item['size'] or blob.crc32c!=item['crc32c']:raise ValueError('Pinned checkpoint metadata mismatch')
   import google_crc32c
   def crc(p):
    c=google_crc32c.Checksum()
    with p.open('rb') as f:
     for b in iter(lambda:f.read(8*1024*1024),b''):c.update(b)
    return base64.b64encode(c.digest()).decode()
   if not path.exists() or path.stat().st_size!=item['size'] or crc(path)!=item['crc32c']:
    partial=path.with_name(path.name+'.partial');blob.download_to_filename(str(partial),if_generation_match=item['generation'],checksum='crc32c',timeout=600)
    if partial.stat().st_size!=item['size'] or crc(partial)!=item['crc32c']:raise ValueError('Downloaded checkpoint checksum mismatch')
    partial.replace(path)
   records.append(dict(path=item['path'],size=item['size'],sha256=sha(path)))
  # The recovery bundle includes code, not host credentials or raw responses.
  with tarfile.open(dest/'runtime-sources.tar.gz','r:gz') as archive:
   members=archive.getmembers()
   if len(members)>200 or sum(m.size for m in members)>10*1024*1024:raise ValueError('Unexpected source archive size')
   for m in members:
    if not m.isfile() or m.name.startswith('/') or '..' in Path(m.name).parts or Path(m.name).suffix not in {'.py','.sh','.json','.md','.yml','.yaml'}:raise ValueError('Unexpected public source archive member')
  (dest/'COMMITTED.json').write_bytes(raw)
  atomic(dest/'TRANSFER.json',dict(source_region=zone,source_receipt=receipt,files=records,format='Orbax full training state, weights, optimizer and data position',optimizer_step=19))
  (dest/'README.md').write_text('# Qwen3 4B Base DeepScaleR step 19\n\nNative Orbax full-state recovery checkpoint, including model weights, optimizer and data position. This repository is not a Transformers from_pretrained export. Source region: europe-west4; target recovery: us-central1 v6e-32. See TRANSFER.json for hashes and COMMITTED.json for original durability evidence.\n')
  api=HfApi(token=(ROOT/'hf-token').read_text().strip());assert api.whoami()['name']=='dureduck'
  phase('UPLOADING_PUBLIC_FULL_STATE',repo=REPO)
  api.create_repo(REPO,repo_type='model',private=False,exist_ok=True)
  if api.repo_info(REPO).private:raise ValueError('Requested repository must be public')
  result=api.upload_folder(repo_id=REPO,folder_path=dest,allow_patterns=[x['path'] for x in records]+['COMMITTED.json','TRANSFER.json','README.md'],commit_message='Publish verified native full-state step-19 recovery checkpoint')
  info=api.repo_info(REPO,revision=result.oid)
  if info.sha!=result.oid:raise ValueError('HF commit verification failed')
  output=dict(repo_id=REPO,revision=result.oid,url='https://huggingface.co/'+REPO,optimizer_step=19,source_region=zone,manifest_sha256=receipt['manifest_sha256'],files=records,at=time.time())
  atomic(ROOT/'hf-receipt.json',output);phase('PUBLIC_FULL_STATE_COMMITTED',repo=REPO,revision=result.oid)
if __name__=='__main__':
 try:main()
 except Exception as e:phase('FAILED',error=type(e).__name__,detail=str(e)[:400]);raise
