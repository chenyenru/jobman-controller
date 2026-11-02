"""Restore published model parameters by revision and verify publication hashes."""
import hashlib,json,pathlib
from huggingface_hub import hf_hub_download,snapshot_download

def restore(receipt):
 step=receipt['step'];repo=receipt['repo'];revision=receipt['revision']
 assert step in [80,160,233] and repo=='dureduck/gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916'
 root=pathlib.Path('/home/rebecca/gemma4-grpo-eval-20260922/hf-checkpoints')/revision
 prefix=f'checkpoints/{step}/model_params/'
 manifest=json.loads(pathlib.Path(hf_hub_download(repo,filename=f'checkpoints/{step}/publication-manifest.json',revision=revision,token=False)).read_text())
 files=[x for x in manifest['files'] if x['path'].startswith(prefix)]
 assert files and manifest['step']==step
 snapshot_download(repo,revision=revision,allow_patterns=[prefix+'*'],local_dir=str(root),token=False,max_workers=8)
 for row in files:
  path=root/row['path'];assert path.is_relative_to(root) and '..' not in path.parts
  digest=hashlib.sha256()
  with path.open('rb') as stream:
   for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
  assert path.stat().st_size==row['bytes'] and digest.hexdigest()==row['sha256'],row['path']
 return str(root/prefix),dict(repo=repo,revision=revision,checkpoint_step=step,verified_files=len(files),publication_manifest_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest())
