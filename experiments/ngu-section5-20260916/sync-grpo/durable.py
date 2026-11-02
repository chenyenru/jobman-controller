"""Immutable, region-local checkpoint publication; no remote prefix listings."""
from common import *
import sys,urllib.request,concurrent.futures,base64
import google_crc32c
from google.cloud import storage
from google.api_core.exceptions import PreconditionFailed,NotFound

def publish(step,diagnostic=False):
 root=R/'smoke-grouped-sampling' if diagnostic else R
 p=json.loads((root/'protocol.json').read_text());work=root/f'step-{step-1:05d}'
 assert json.loads((R/'storage-authorization.json').read_text())['approved']
 assert (work/'training/_METADATA').exists() and (work/'weights/_METADATA').exists()
 record=json.loads((work/'update.json').read_text());assert record['optimizer_step']==step
 req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
 zone=urllib.request.urlopen(req,timeout=10).read().decode().rsplit('/',1)[-1]
 assert zone=='europe-west4-a',zone
 client=storage.Client(project='vision-mix');bucket=client.get_bucket('rebecca_europe_west4')
 assert bucket.location.upper()=='EUROPE-WEST4',bucket.location
 prefix='ngu-sync-grpo/qwen3-4b-base-deepscaler-sync-grpo-20260917/'+('smoke-grouped-sampling/' if diagnostic else '')+f'step-{step:05d}'
 def upload(path,relative):
  checksum=google_crc32c.Checksum()
  with path.open('rb') as f:
   for block in iter(lambda:f.read(16*1024*1024),b''):checksum.update(block)
  crc=base64.b64encode(checksum.digest()).decode();size=path.stat().st_size
  blob=bucket.blob(prefix+'/'+relative);blob.chunk_size=16*1024*1024
  try:blob.reload()
  except NotFound:
   try:blob.upload_from_filename(str(path),if_generation_match=0,checksum='crc32c',timeout=600)
   except PreconditionFailed:blob.reload()
  assert int(blob.size)==size and blob.crc32c==crc,(relative,'durable checksum mismatch')
  return dict(path=relative,size=size,crc32c=crc,generation=int(blob.generation))
 # rglob is deliberately limited to these worker-local checkpoint directories.
 paths=[(f,str(f.relative_to(work))) for d in ['training','weights'] for f in sorted((work/d).rglob('*')) if f.is_file()]
 # Raw responses and per-token probabilities remain local pending separate approval.
 batch=json.loads((work/'batch.json').read_text())
 save(work/'data-state.json',dict(optimizer_step=step,next_cursor=batch['next_cursor'],attempted_groups=batch['attempted_groups'],dataset_revision=p['dataset_revision'],seed=p['seed']))
 paths += [(work/n,n) for n in ['data-state.json','update.json']]
 paths += [(root/'protocol.json','protocol.json')]
 if not diagnostic:
  paths += [(R/'runtime-sources.tar.gz','runtime-sources.tar.gz')]
 phase('DURABLE_CHECKPOINT_UPLOAD',optimizer_step=step)
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(upload,*x) for x in paths];files=[]
  for future in concurrent.futures.as_completed(futures):
   files.append(future.result())
   phase('DURABLE_CHECKPOINT_UPLOAD',optimizer_step=step,files_uploaded=len(files),files_total=len(paths),bytes_uploaded=sum(f['size'] for f in files))
  files.sort(key=lambda f:f['path'])
 manifest=dict(raw_responses_included=False,usable_for_training=not diagnostic,optimizer_step=step,protocol_hash=p['protocol_hash'],region='europe-west4',bucket=bucket.name,prefix=prefix,files=files)
 payload=json.dumps(manifest,sort_keys=True).encode();blob=bucket.blob(prefix+'/COMMITTED.json')
 try:blob.upload_from_string(payload,content_type='application/json',if_generation_match=0)
 except PreconditionFailed:assert blob.download_as_bytes()==payload
 manifest['manifest_sha256']=hashlib.sha256(payload).hexdigest();save(work/'durable.json',manifest)
 save(R/('diagnostic-durable.json' if diagnostic else 'latest-durable.json'),dict(optimizer_step=step,manifest_uri='gs://'+bucket.name+'/'+prefix+'/COMMITTED.json',manifest_sha256=manifest['manifest_sha256'],protocol_hash=p['protocol_hash']))
 phase('DURABLE_CHECKPOINT_SAVED',optimizer_step=step)
 if not diagnostic:
  from checkpoint_io import retire_old
  retire_old(step)
if __name__=='__main__':publish(int(sys.argv[1]))
