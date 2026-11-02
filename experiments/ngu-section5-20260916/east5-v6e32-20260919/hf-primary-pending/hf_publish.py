"""Publish an already-complete worker-local checkpoint directly to public HF."""
from common import *
import sys,fcntl,re
from huggingface_hub import HfApi,CommitOperationDelete,CommitOperationAdd,hf_hub_download
from checkpoint_policy import retired_versions,safe_member
REPO='dureduck/qwen3-4b-base-deepscaler-sync-grpo-20260917'
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()

def cleanup(api,step):
 # Scope is this experiment repository only. Keep unrelated content and pins.
 info=api.repo_info(REPO,files_metadata=True);files=info.siblings
 steps=sorted({int(m.group(1)) for f in files if (m:=re.match(r'^checkpoints/step-(\d{5})/',f.rfilename))})
 pins=config()['checkpoint_policy'].get('pinned_steps',[])
 remove=retired_versions(steps,keep=3,pinned=pins)
 if not remove:return dict(removed=[],retained=steps)
 prefixes=tuple(f'checkpoints/step-{s:05d}/' for s in remove)
 protected={f.lfs.sha256 for f in files if f.lfs and not f.rfilename.startswith(prefixes)}
 refs=api.list_repo_refs(REPO)
 extra_refs=bool(refs.tags or refs.converts or len(refs.branches)!=1 or refs.branches[0].name!='main')
 # Determine exact obsolete blobs before removing the directory entries.
 lfs=[] if extra_refs else [f for f in api.list_lfs_files(REPO) if f.filename.startswith(prefixes) and f.file_oid not in protected]
 deleted=api.create_commit(REPO,operations=[CommitOperationDelete(f'checkpoints/step-{s:05d}',is_folder=True) for s in remove],parent_commit=info.sha,commit_message='Retain latest three experiment checkpoints and explicit pins')
 if lfs:api.permanently_delete_lfs_files(REPO,lfs,rewrite_history=True)
 receipt=dict(removed=remove,retained=[s for s in steps if s not in remove],purged_blob_count=len(lfs),history_cleanup_blocked_by_other_refs=extra_refs,at=time.time())
 save(R/'hf-cleanup-latest.json',receipt)
 return receipt

def main(step):
 with (R/'hf-publish.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  claim=json.loads((R/'claim.json').read_text());stage=R/'local-checkpoints'/claim['run_id']/f'step-{step:05d}'
  committed=json.loads((stage/'COMMITTED.json').read_text());assert committed['step']==step and committed['run_id']==claim['run_id']
  assert all((stage/k/'_METADATA').is_file() for k in ['weights','training'])
  save(stage/'protocol.json',config())
  (stage/'README.md').write_text('# Qwen3-4B DeepScaleR full-state checkpoint\n\nOrbax model weights, FP32 master parameters, Adam optimizer state and COMMITTED.json data cursor. Restore with the pinned runtime and protocol.json. No credentials or source training data are included.\n')
  entries=[]
  for path in sorted(stage.rglob('*')):
   if path.is_symlink():raise ValueError('Checkpoint symlink rejected')
   if not path.is_file() or path.name=='manifest.json':continue
   name=path.relative_to(stage).as_posix();assert safe_member(name)
   entries.append(dict(path=name,size=path.stat().st_size,sha256=digest(path)))
  manifest=dict(schema=2,step=step,run_id=claim['run_id'],protocol_hash=config()['protocol_hash'],full_optimizer_and_data_state=True,checkpoint=committed,files=entries)
  save(stage/'manifest.json',manifest)
  api=HfApi(token=(R/'hf-token-v2').read_text().strip());assert api.whoami()['name']==REPO.split('/')[0]
  api.create_repo(REPO,repo_type='model',private=False,exist_ok=True);assert not api.repo_info(REPO).private
  prefix=f'checkpoints/step-{step:05d}'
  # Existing completed versions are immutable; a retry verifies their manifest.
  head=api.repo_info(REPO).sha
  remote=api.get_paths_info(REPO,[prefix+'/manifest.json'],revision=head)
  if remote:
   old=json.loads(Path(hf_hub_download(REPO,prefix+'/manifest.json',revision=head,token=api.token)).read_text())
   assert old['files']==manifest['files'],'Conflicting checkpoint step already exists'
   revision=head
  else:
   result=api.upload_folder(repo_id=REPO,folder_path=stage,path_in_repo=prefix,parent_commit=head,commit_message=f'Public full training checkpoint {step}')
   revision=result.oid
  remote_files=api.repo_info(REPO,revision=revision,files_metadata=True).siblings
  lookup={f.rfilename:f for f in remote_files}
  for entry in entries:
   remote=lookup[prefix+'/'+entry['path']];assert remote.size==entry['size']
   if remote.lfs:assert remote.lfs.sha256==entry['sha256']
  pointer=dict(schema=2,step=step,repo_id=REPO,path=prefix,manifest_sha256=digest(stage/'manifest.json'),checkpoint=committed,at=time.time())
  result=api.upload_file(repo_id=REPO,path_in_repo='LATEST.json',path_or_fileobj=json.dumps(pointer,sort_keys=True).encode(),parent_commit=revision,commit_message=f'Promote verified public checkpoint {step}')
  receipt=dict(pointer,revision=result.oid,restore_verified=False,transport='huggingface')
  save(R/'hf-latest.json',receipt)
  try:retention=cleanup(api,step)
  except Exception as e:retention={'error':str(e),'at':time.time()};save(R/'hf-cleanup-error.json',retention)
  receipt.update(revision=api.repo_info(REPO).sha,retention=retention);save(R/'hf-latest.json',receipt)
  print('PUBLIC_FULL_STATE_COMMITTED',REPO,step,flush=True)
if __name__=='__main__':
 try:main(int(sys.argv[1]))
 except BaseException as e:save(R/'hf-error.json',dict(at=time.time(),error=str(e),step=int(sys.argv[1])));raise
