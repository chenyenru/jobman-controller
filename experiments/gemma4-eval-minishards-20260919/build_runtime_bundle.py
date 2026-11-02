"""Private same-region evaluation runtime cache; no checkpoints or credentials."""
import pathlib,json,hashlib,subprocess,urllib.request,time
from google.cloud import storage
P=pathlib.Path('/home/rebecca/gemma4-eval-minishards-20260919');root=pathlib.Path('/home/rebecca');bundle=P/'runtime-bundle.tar.gz'
zone=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})).read().decode().split('/')[-1];b=storage.Client().bucket('rebecca_europe_west4');b.reload();assert zone.rsplit('-',1)[0]=='europe-west4' and b.location.upper()=='EUROPE-WEST4'
paths=['gemma4-cot6144-eval-runtime/maxtext','gemma4-cot6144-eval-runtime/venv','gemma4-cot6144-eval-20260919/worker-staging/python-3.12.14']+['gemma4-cot6144-eval-20260919/'+n for n in ['tokenizer','gsm8k.json','math500.json','gsm8k-source.json','math500-source.json','chat_template.jinja','scoring_worker.py','scoring-versions.json','scoring-deps','tracked_entry.py']]
subprocess.run(['tar','-C',str(root),'--exclude=.git','--exclude=__pycache__','--exclude=*.pyc','--exclude=.netrc','--exclude=.hf-token','-czf',str(bundle),*paths],check=True)
h=hashlib.file_digest(bundle.open('rb'),'sha256').hexdigest();name='afterpretraining/evaluation-runtime/gemma4-cachefix-20260919/'+h+'.tar.gz';blob=b.blob(name);blob.upload_from_filename(str(bundle),if_generation_match=0,timeout=600,checksum='crc32c');blob.reload()
receipt=dict(uri='gs://'+b.name+'/'+name,bucket_region=b.location,sha256=h,bytes=bundle.stat().st_size,generation=blob.generation,paths=paths,created_at=time.time())
p=P/'runtime-bundle.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(receipt,indent=2));tmp.replace(p);print(json.dumps(receipt),flush=True)
