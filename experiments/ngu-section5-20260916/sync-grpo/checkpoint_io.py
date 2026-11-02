"""Region-bound recovery and retention for this one synchronous workload."""
from common import *
import base64,shutil,urllib.request,concurrent.futures
from google.cloud import storage
from google.api_core.exceptions import NotFound,PreconditionFailed
import google_crc32c
PREFIX='ngu-sync-grpo/qwen3-4b-base-deepscaler-sync-grpo-20260917'
def bucket():
 auth=json.loads((R/'storage-authorization.json').read_text());assert auth['approved']
 req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
 assert urllib.request.urlopen(req,timeout=10).read().decode().rsplit('/',1)[-1]=='europe-west4-a'
 b=storage.Client(project='vision-mix').get_bucket('rebecca_europe_west4');assert b.location.upper()=='EUROPE-WEST4';return b
def manifest(step, receipt=None):
 assert isinstance(step,int) and 1<=step<=1000
 b=bucket();name=f'{PREFIX}/step-{step:05d}/COMMITTED.json';raw=b.blob(name).download_as_bytes();m=json.loads(raw)
 assert m['usable_for_training'] and m['optimizer_step']==step and m['bucket']==b.name and m['prefix']==name.rsplit('/',1)[0]
 assert m['protocol_hash'] in config().get('accepted_checkpoint_protocol_hashes',[])+[config()['protocol_hash']]
 if receipt is not None:
  from replacement_manifest import validate
  m=validate(raw,receipt,config()['protocol_hash'])
  if receipt['optimizer_step']!=step:raise ValueError('Requested restore step differs from receipt')
 return b,m,hashlib.sha256(raw).hexdigest()
def crc(path):
 c=google_crc32c.Checksum()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(16*1024*1024),b''):c.update(block)
 return base64.b64encode(c.digest()).decode()
def restore(step, receipt=None):
 w=R/f'step-{step-1:05d}'
 if receipt is None and all((w/n).exists() for n in ['training/_METADATA','weights/_METADATA','update.json']) and not (w/'restore-in-progress.json').exists():return
 # A replacement receipt always revalidates manifest and exact file checksums.
 b,m,digest=manifest(step,receipt=receipt);save(w/'restore-in-progress.json',dict(manifest_sha256=digest,at=time.time()));phase('RESTORING_DURABLE_CHECKPOINT',optimizer_step=step)
 def download(f):
  rel=Path(f['path']);assert not rel.is_absolute() and '..' not in rel.parts
  assert rel.parts[0] in ['training','weights','batch.json','data-state.json','update.json','protocol.json','runtime-sources.tar.gz']
  target=w/rel;target.parent.mkdir(parents=True,exist_ok=True)
  if target.exists() and target.stat().st_size==f['size'] and crc(target)==f['crc32c']:return f['size']
  if rel.parts[0] in ['batch.json','data-state.json','update.json'] and target.exists():raise RuntimeError('Refusing to overwrite conflicting completed work')
  tmp=target.with_name(target.name+'.recovery-partial')
  b.blob(m['prefix']+'/'+f['path'],generation=f['generation']).download_to_filename(str(tmp),checksum='crc32c',timeout=600)
  assert tmp.stat().st_size==f['size'] and crc(tmp)==f['crc32c'];tmp.replace(target)
  return f['size']
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(download,f) for f in m['files']];completed=0;byte_count=0
  for future in concurrent.futures.as_completed(futures):
   byte_count+=future.result();completed+=1
   phase('RESTORING_DURABLE_CHECKPOINT',optimizer_step=step,files_restored=completed,files_total=len(futures),bytes_restored=byte_count)
 assert (w/'training/_METADATA').exists() and (w/'weights/_METADATA').exists()
 save(w/'durable.json',dict(m,manifest_sha256=digest));(w/'restore-in-progress.json').unlink();phase('DURABLE_CHECKPOINT_RESTORED',optimizer_step=step)
def evict_loaded_previous(step):
 # Caller has restored and device-synchronized the full state. The durable
 # predecessor remains available if this update fails before its commit.
 if not step:return
 w=R/f'step-{step-1:05d}';local=json.loads((w/'durable.json').read_text());_,m,digest=manifest(step)
 assert local['manifest_sha256']==digest
 for n in ['weights','training']:
  if (w/n).exists():shutil.rmtree(w/n)
 save(w/'local-payload-evicted.json',dict(at=time.time(),durable_manifest_sha256=digest))
def retire_old(step):
 # Keep the latest two full states; retain small immutable history manifests.
 if step<3:return
 old=step-2;b,m,digest=manifest(old);marker=b.blob(m['prefix']+'/RETIRED.json')
 try:marker.reload();return
 except NotFound:pass
 for f in m['files']:
  if f['path'].split('/')[0] not in ['weights','training']:continue
  try:b.blob(m['prefix']+'/'+f['path'],generation=f['generation']).delete(if_generation_match=f['generation'])
  except NotFound:pass
 try:marker.upload_from_string(json.dumps(dict(replaced_by=step,manifest_sha256=digest)),if_generation_match=0,content_type='application/json')
 except PreconditionFailed:pass
