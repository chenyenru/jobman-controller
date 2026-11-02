import json,hashlib,time,os
from pathlib import Path
from huggingface_hub import snapshot_download
R=Path('/home/rebecca/eval-autostart-20260916/attempts/qwen-sft-gsm8k-6808463006682999565');D=R/'memory';D.mkdir(exist_ok=True)
repo='dureduck/qwen3.5-35b-a3b-gsm8k-sft-step934';rev='549b74c9a5e67dd7d864bffd33d579278ffb19fe'
token=(R/'.hf-token').read_text().strip()
snapshot_download(repo,revision=rev,local_dir=D,token=token,allow_patterns=['native_checkpoint/**','checkpoint-manifest.json','verified-upload.json'],max_workers=8)
m=json.loads((D/'checkpoint-manifest.json').read_text());assert m['checkpoint_step']==934
for f in m['files']:
 p=D/f['path'];assert p.stat().st_size==f['bytes'];h=hashlib.sha256()
 with p.open('rb') as stream:
  for c in iter(lambda:stream.read(8*1024*1024),b''):h.update(c)
 assert h.hexdigest()==f['sha256'],f['path']
snapshot_download('Qwen/Qwen3.5-35B-A3B-Base',revision='0f0813072d2358973511097385626f21fcb6d422',local_dir=R/'qwen-assets',token=token,allow_patterns=['*.json','*.txt','*.jinja'])
(R/'checkpoint-ready.json').write_text(json.dumps({'phase':'CHECKPOINT_VERIFIED','repo':repo,'revision':rev,'local_checkpoint':str(D/'native_checkpoint'),'files':len(m['files']),'all_sha256_verified':True,'observed_at':time.time()},indent=2)+'\n')
print('Checkpoint download and SHA256 verification complete',flush=True)

(R/".hf-token").unlink(missing_ok=True)

(R/'checkpoints.json').write_text(json.dumps({'qwen-sft':{'uri':str(D/'native_checkpoint'),'repo':repo,'revision':rev,'region':'europe-west4','verified_manifest_sha256':hashlib.sha256((D/'checkpoint-manifest.json').read_bytes()).hexdigest(),'all_sha256_verified':True}},indent=2))
