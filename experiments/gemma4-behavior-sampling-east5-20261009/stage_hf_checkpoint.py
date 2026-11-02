"""Stage one public checkpoint's model_params from HF into rebecca_east5 (runs on an east5 TPU host). Read-only on HF.
Usage: stage_hf_checkpoint.py STEP REVISION [REPO DEST_PREFIX]  (2026-10-16: generalized from stage_sft_checkpoint.py for Human-SFT s233)

Same-region only: refuses unless this host and the bucket are both us-east5. Hash-verifies every file
against the checkpoint's publication manifest, uploads create-once, writes a receipt, removes the local copy.
"""
import hashlib,json,os,pathlib,shutil,subprocess,sys,time,urllib.request
REPO=sys.argv[3] if len(sys.argv)>3 else 'dureduck/gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916'
step=int(sys.argv[1]);revision=sys.argv[2]
assert step in (80,160,233) and len(revision)==40 and REPO.startswith('dureduck/gemma4-26b-a4b-gsm8k-')
zone=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})).read().decode().split('/')[-1]
assert zone.startswith('us-east5-'),zone
loc=subprocess.run(['gcloud','storage','buckets','describe','gs://rebecca_east5','--format=value(location)'],capture_output=True,text=True,check=True).stdout.strip()
assert loc=='US-EAST5',loc
dest=(sys.argv[4].rstrip('/') if len(sys.argv)>4 else 'gs://rebecca_east5/afterpretraining/grpo-gsm8k/sft-cot6144-inputs')+f'/{revision}/checkpoints/{step}'
assert dest.startswith('gs://rebecca_east5/afterpretraining/'),dest
root=pathlib.Path('/home/rebecca/sft-cot6144-stage')/revision
status=pathlib.Path(f'/home/rebecca/sft-cot6144-stage/step{step}.status.json')
def st(phase,**kw):
 t=status.with_suffix('.tmp');t.write_text(json.dumps(dict(phase=phase,at=time.time(),step=step,revision=revision,dest=dest,**kw)));t.replace(status)
from huggingface_hub import hf_hub_download,snapshot_download
st('DOWNLOADING')
manifest_path=hf_hub_download(REPO,f'checkpoints/{step}/publication-manifest.json',revision=revision,token=False,local_dir=str(root))
manifest=json.loads(pathlib.Path(manifest_path).read_text());assert manifest['step']==step
want=[f for f in manifest['files'] if f['path'].startswith(f'checkpoints/{step}/model_params/') or f['path']==f'checkpoints/{step}/_CHECKPOINT_METADATA']
has_ckmeta=any(f['path']==f'checkpoints/{step}/_CHECKPOINT_METADATA' for f in want)   # absent in some publications
for attempt in range(6):
 try:snapshot_download(REPO,revision=revision,allow_patterns=[f'checkpoints/{step}/model_params/*',f'checkpoints/{step}/_CHECKPOINT_METADATA'],local_dir=str(root),token=False,max_workers=8);break
 except Exception as e:st('DOWNLOAD_RETRY',error=str(e)[:400]);time.sleep(30*(attempt+1))
st('VERIFYING')
for row in want:
 p=root/row['path'];h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 assert p.stat().st_size==row['bytes'] and h.hexdigest()==row['sha256'],row['path']
st('UPLOADING',files=len(want),bytes=sum(r['bytes'] for r in want))
src=root/f'checkpoints/{step}'
subprocess.run(['gcloud','storage','cp','-r','--no-clobber',str(src/'model_params'),dest+'/'],check=True)
if has_ckmeta:subprocess.run(['gcloud','storage','cp','--no-clobber',str(src/'_CHECKPOINT_METADATA'),dest+'/_CHECKPOINT_METADATA'],check=True)
receipt=dict(has_checkpoint_metadata=has_ckmeta,repo=REPO,revision=revision,step=step,dest=dest,load_parameters_path=dest+'/model_params',files=len(want),bytes=sum(r['bytes'] for r in want),
 publication_manifest_sha256=hashlib.sha256(pathlib.Path(manifest_path).read_bytes()).hexdigest(),files_sha256={r['path']:r['sha256'] for r in want})
r=json.dumps(receipt,indent=1);pathlib.Path(f'/home/rebecca/sft-cot6144-stage/step{step}.receipt.json').write_text(r)
subprocess.run(['gcloud','storage','cp','-',dest+'/stage-receipt.json'],input=r,text=True,check=True)
shutil.rmtree(root)
st('DONE',receipt=f'/home/rebecca/sft-cot6144-stage/step{step}.receipt.json')
