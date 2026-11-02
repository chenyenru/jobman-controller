"""Fetch only public revision-pinned input assets; no credentials or cloud copies."""
import concurrent.futures,hashlib,json,time,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parent
P=json.loads((R/'protocol.json').read_text())
OUT=R/'replacement-staging/assets'
SPECS=[('model/'+name, f"https://huggingface.co/{P['model']}/resolve/{P['model_revision']}/{name}",None) for name in ('config.json','tokenizer.json','tokenizer_config.json')]
SPECS.append(('data/data/train-00000-of-00001.parquet',f"https://huggingface.co/datasets/{P['dataset']}/resolve/{P['dataset_revision']}/data/train-00000-of-00001.parquet",P['dataset_sha256']))
def fetch(spec):
 name,url,expected=spec;target=OUT/name;target.parent.mkdir(parents=True,exist_ok=True)
 try:
  if target.exists():raw=target.read_bytes()
  else:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Rebecca-TPU-recovery'}),timeout=90) as response:raw=response.read(64*1024*1024+1)
   if len(raw)>64*1024*1024:raise ValueError('Asset exceeds bounded size')
  digest=hashlib.sha256(raw).hexdigest()
  if expected and digest!=expected:raise ValueError('Pinned dataset hash mismatch')
  if name.endswith('.json'):json.loads(raw)
  if not target.exists():
   with target.open('xb') as stream:stream.write(raw)
  return dict(path=name,source=url,sha256=digest,bytes=len(raw),expected_hash_verified=bool(expected))
 except Exception as e:return dict(path=name,error_type=type(e).__name__,error=str(e)[:300])
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(fetch,SPECS))
receipt={'prepared_at':time.time(),'protocol_hash':P['protocol_hash'],'model_revision':P['model_revision'],'dataset_revision':P['dataset_revision'],'files':results,'all_downloaded':all('error' not in x for x in results),'remote_staging_complete':False,'credentials_used':False}
(R/'replacement-staging/assets.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
