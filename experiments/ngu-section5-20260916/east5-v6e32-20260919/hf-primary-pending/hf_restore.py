"""Restore only the pinned checkpoint files from public HF, with SHA256 checks."""
from common import *
import shutil
from huggingface_hub import hf_hub_download,snapshot_download
from checkpoint_policy import safe_member

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
source=json.loads((R/'imported.json').read_text());receipt=source['hf_receipt'];claim=json.loads((R/'claim.json').read_text())
assert receipt['repo_id']=='dureduck/qwen3-4b-base-deepscaler-sync-grpo-20260917'
manifest_path=Path(hf_hub_download(receipt['repo_id'],receipt['path']+'/manifest.json',revision=receipt['revision']))
assert digest(manifest_path)==receipt['manifest_sha256'];manifest=json.loads(manifest_path.read_text());assert manifest['step']==source['step']
assert all(safe_member(e['path']) for e in manifest['files'])
needed=sum(e['size'] for e in manifest['files']);assert shutil.disk_usage(R).free>needed+2*1024**3
cache=R/'hf-download';snapshot_download(receipt['repo_id'],revision=receipt['revision'],allow_patterns=[receipt['path']+'/**'],local_dir=cache,max_workers=4)
staged=cache/receipt['path']
for entry in manifest['files']:
 p=staged/entry['path'];assert not p.is_symlink() and p.stat().st_size==entry['size'] and digest(p)==entry['sha256']
target=Path(source['weights']).parent;assert target.resolve().is_relative_to((R/'local-checkpoints'/claim['run_id']).resolve());target.parent.mkdir(parents=True,exist_ok=True)
if target.exists():raise ValueError('Refusing to overwrite restored local checkpoint')
staged.rename(target);save(R/'hf-restore-receipt.json',dict(step=source['step'],revision=receipt['revision'],at=time.time(),verified_hashes=True))
print('HF_FULL_STATE_RESTORED',source['step'],flush=True)
