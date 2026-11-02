from common import *
import concurrent.futures,urllib.request,tempfile
from google.cloud import storage
from google.api_core.exceptions import NotFound

def run():
 c=json.loads((R/'claim.json').read_text());source=json.loads((R/'hf-source.json').read_text())
 assert source['optimizer_step']==19
 zone=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'}),timeout=10).read().decode().split('/')[-1]
 assert zone=='us-east5-a'
 b=storage.Client(project='vision-mix').get_bucket('rebecca_east5');assert b.location.upper()=='US-EAST5'
 prefix='ngu-sync-grpo/multihost-20260919/'+c['run_id'];dest=prefix+'/import-step19'
 def transfer(f):
  name=f['path'];assert not Path(name).is_absolute() and '..' not in Path(name).parts
  blob=b.blob(dest+'/'+name)
  try:
   blob.reload(timeout=30)
   if blob.size==f['size'] and (blob.metadata or {}).get('sha256')==f['sha256']:return
   raise ValueError('Conflicting checkpoint object: '+name)
  except NotFound:pass
  url='https://huggingface.co/'+source['repo_id']+'/resolve/'+source['revision']+'/'+name
  tmp=R/('import-'+hashlib.sha256(name.encode()).hexdigest()+'.partial');h=hashlib.sha256();size=0
  with urllib.request.urlopen(url,timeout=120) as remote,tmp.open('wb') as out:
   while chunk:=remote.read(8*1024*1024):out.write(chunk);h.update(chunk);size+=len(chunk)
  assert size==f['size'] and h.hexdigest()==f['sha256'],name
  blob.metadata={'sha256':f['sha256']};blob.upload_from_filename(str(tmp),if_generation_match=0,checksum='crc32c',timeout=900)
  tmp.unlink();print('IMPORTED',name,size,flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(transfer,source['files']))
 data=json.loads(b.blob(dest+'/data-state.json').download_as_bytes(timeout=30));assert data['optimizer_step']==19 and data['seed']==config()['seed'] and data['dataset_revision']==config()['dataset_revision']
 result=dict(step=19,weights='gs://'+b.name+'/'+dest+'/weights',training='gs://'+b.name+'/'+dest+'/training',next_cursor=data['next_cursor'],prefix=prefix,bucket=b.name,source_repo=source['repo_id'],source_revision=source['revision'],source_files=source['files'],imported_at=time.time())
 raw=json.dumps(result,sort_keys=True);b.blob(dest+'/IMPORT_COMMITTED.json').upload_from_string(raw,content_type='application/json',if_generation_match=0,timeout=60)
 save(R/'imported.json',result);print('FULL_STATE_STEP19_IMPORTED',flush=True)
if __name__=='__main__':run()
