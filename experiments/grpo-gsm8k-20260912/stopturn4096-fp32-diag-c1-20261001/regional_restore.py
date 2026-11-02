"""Seed a pinned public native checkpoint into this worker's regional bucket."""
import hashlib,json,time,urllib.request,urllib.parse
from pathlib import Path

RESTORE_TIMEOUT_SECONDS=12*3600

def seed(plan,worker):
 q=plan.get('regional_restore')
 if not q:return
 from google.cloud import storage
 region=plan['env']['TPU_ZONE'].rsplit('-',1)[0]
 actual=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})).read().decode().split('/')[-1].rsplit('-',1)[0]
 assert actual==region
 uri=plan['output_uri'].rstrip('/')+'/'+plan['job_id']+'/checkpoints/actor/'+str(q['step'])
 bucket,prefix=uri.removeprefix('gs://').split('/',1);b=storage.Client().bucket(bucket);b.reload();assert b.location.lower()==region
 marker=b.blob(prefix+'/.regional-restore.json')
 if worker:
  # Worker 0 moves the whole checkpoint HF -> regional bucket. At 116 GB that
  # exceeded the old fixed 2h budget, so peers died at 95% and took the run with
  # them. Wait long enough for a full-size seed, and say so while waiting.
  started=time.time();deadline=started+RESTORE_TIMEOUT_SECONDS;announced=0.0
  while time.time()<deadline:
   if marker.exists():
    v=json.loads(marker.download_as_bytes());assert v['revision']==q['revision'] and v['step']==q['step'];return
   if time.time()-announced>=300:
    announced=time.time();print('regional restore: awaiting worker-0 seed marker, %.0f min elapsed'%((announced-started)/60),flush=True)
   time.sleep(10)
  raise RuntimeError('Timed out waiting for full-state regional restore after %.1f h'%(RESTORE_TIMEOUT_SECONDS/3600.))
 m=q['manifest'];assert m['checkpoint_step']==q['step'] and {'model_params','optimizer_state'}<=set(m['metadata']['item_handlers'])
 staging=Path(plan['cwd'])/'regional-seed';staging.mkdir(exist_ok=True)
 metadata=[]
 def upload(row):
  rel=row['path'].removeprefix(q['prefix']+'/');assert rel!=row['path'] and not Path(rel).is_absolute() and '..' not in Path(rel).parts
  target=b.blob(prefix+'/'+rel)
  if target.exists():
   target.reload();assert target.size==row['bytes'] and (target.metadata or {}).get('source_sha256')==row['sha256'];return
  f=staging/(hashlib.sha256(rel.encode()).hexdigest()+'.part');h=hashlib.sha256();size=0
  url='https://huggingface.co/'+q['repo']+'/resolve/'+q['revision']+'/'+urllib.parse.quote(row['path'],safe='/')
  with urllib.request.urlopen(url,timeout=180) as response,f.open('wb') as out:
   while True:
    chunk=response.read(8*1024**2)
    if not chunk:break
    h.update(chunk);size+=len(chunk);out.write(chunk)
  assert size==row['bytes'] and h.hexdigest()==row['sha256']
  target.metadata={'source_sha256':row['sha256'],'hf_revision':q['revision']};target.upload_from_filename(str(f),if_generation_match=0,checksum='crc32c',timeout=600);f.unlink()
 for row in m['files']:
  if row['path'] in [q['prefix']+'/_CHECKPOINT_METADATA',q['prefix']+'/commit_success.txt']:metadata.append(row)
  else:upload(row)
 for row in metadata:upload(row)
 if not marker.exists():marker.upload_from_string(json.dumps({'revision':q['revision'],'step':q['step']}),if_generation_match=0)
