"""Seed the selected public HF checkpoint into a same-region recovery root."""
import concurrent.futures,hashlib,json,time,urllib.request,urllib.parse
from pathlib import Path
from google.cloud import storage
P=Path(__file__).parent
PLAN=json.loads((P/'plan.json').read_text());Q=PLAN['resume_request'];M=json.loads((P/'source-publication-manifest.json').read_text())
def atomic(path,value):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2));t.replace(path)
def status(phase,**kw):atomic(P/'seed-status.json',dict(phase=phase,at=time.time(),**kw))
def main():
 zone=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'}),timeout=20).read().decode().split('/')[-1]
 assert zone.rsplit('-',1)[0]=='europe-west4'
 b=storage.Client().bucket('rebecca_europe_west4');b.reload();assert b.location.upper()=='EUROPE-WEST4'
 assert Q['revision']=='df4e4b3c9e4f45ca3fe628665cf4abb0298fdd33' and M['checkpoint_step']==2
 assert {'model_params','optimizer_state'}<=set(M['metadata']['item_handlers'])
 dest=Q['target_actor_root']+'/2/';assert dest.startswith('gs://rebecca_europe_west4/')
 prefix=dest.split('/',3)[3];stage=P/'seed-staging';stage.mkdir(exist_ok=True)
 receipt_path=P/'seed-files.json';done=json.loads(receipt_path.read_text()) if receipt_path.exists() else {};entries=M['files'];tot=sum(x['bytes'] for x in entries)
 def one(row):
  assert row['path'].startswith(Q['prefix']+'/')
  rel=row['path'][len(Q['prefix'])+1:];assert '..' not in Path(rel).parts and not rel.startswith('/')
  assert rel.split('/')[0] in {'model_params','optimizer_state','_CHECKPOINT_METADATA','commit_success.txt'}
  target=b.blob(prefix+rel)
  if target.exists():
   target.reload();assert target.size==row['bytes'] and target.metadata.get('source_sha256')==row['sha256'];return rel,dict(bytes=row['bytes'],sha256=row['sha256'],generation=target.generation)
  f=stage/(hashlib.sha256(rel.encode()).hexdigest()+'.part');url='https://huggingface.co/'+Q['repo']+'/resolve/'+Q['revision']+'/'+urllib.parse.quote(row['path'],safe='/')
  for attempt in range(3):
   try:
    h=hashlib.sha256();size=0
    with urllib.request.urlopen(url,timeout=180) as response,f.open('wb') as out:
     while True:
      chunk=response.read(8*1024*1024)
      if not chunk:break
      out.write(chunk);h.update(chunk);size+=len(chunk)
    assert size==row['bytes'] and h.hexdigest()==row['sha256'],rel+' integrity mismatch'
    target.metadata=dict(source_sha256=row['sha256'],hf_revision=Q['revision'])
    target.upload_from_filename(str(f),if_generation_match=0,checksum='crc32c',timeout=600)
    f.unlink();return rel,dict(bytes=size,sha256=h.hexdigest(),generation=target.generation)
   except Exception:
    if attempt==2:raise
    time.sleep(5*(attempt+1))
 metadata=[x for x in entries if x['path'].endswith('/_CHECKPOINT_METADATA') and x['path']==Q['prefix']+'/_CHECKPOINT_METADATA'];assert len(metadata)==1
 pending=[x for x in entries if x not in metadata and x['path']!=Q['prefix']+'/commit_success.txt' and x['path'][len(Q['prefix'])+1:] not in done]
 status('DOWNLOADING_AND_SEEDING',objects=len(done),total_objects=len(entries),bytes=sum(x['bytes'] for x in done.values()),total_bytes=tot)
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
  for rel,receipt in pool.map(one,pending):
   done[rel]=receipt;atomic(receipt_path,done);status('DOWNLOADING_AND_SEEDING',objects=len(done),total_objects=len(entries),bytes=sum(x['bytes'] for x in done.values()),total_bytes=tot)
 rel,receipt=one(metadata[0]);done[rel]=receipt;atomic(receipt_path,done)
 for marker in [x for x in entries if x['path']==Q['prefix']+'/commit_success.txt']:
  rel,receipt=one(marker);done[rel]=receipt;atomic(receipt_path,done)
 assert len(done)==len(entries)
 status('COMPLETE',objects=len(done),bytes=tot,step=2,checkpoint_uri=dest.rstrip('/'),revision=Q['revision'],restore_verified=False)
if __name__=='__main__':
 try:main()
 except Exception as e:status('FAILED',error=repr(e));raise
