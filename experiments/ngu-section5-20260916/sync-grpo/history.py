"""Keep raw responses and per-token probabilities compressed on this worker only."""
from common import *
import tarfile,sys

def prune_raw(ow):
 # A replacement restores training state, not older worker-local histories.
 # Missing history means retain any raw data; never infer durable preservation.
 if not (ow/'history.json').exists():return False
 saved=json.loads((ow/'history.json').read_text())
 assert hashlib.sha256((ow/'rollouts.tar.gz').read_bytes()).hexdigest()==saved['archive_sha256']
 for f in list(ow.glob('group-*.json'))+list(ow.glob('actor-logps-*.json'))+[ow/'batch.json']:f.unlink(missing_ok=True)
 return True

def publish(step):
 w=R/f'step-{step-1:05d}';archive=w/'rollouts.tar.gz'
 if not archive.exists():
  assert (w/'batch.json').exists() and (w/'update.json').exists()
  files=sorted(set(w.glob('group-*.json'))|set(w.glob('actor-logps-*.json')))
  files += [w/n for n in ['batch.json','update.json','generation-resolved.json','resolved-trainer.json'] if (w/n).exists()]
  expected={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files};tmp=w/'rollouts.tar.gz.partial'
  with tarfile.open(tmp,'w:gz') as tar:
   for f in files:tar.add(f,arcname=f.name,recursive=False)
  with tarfile.open(tmp,'r:gz') as tar:
   assert {m.name for m in tar.getmembers()}==set(expected)
   for name,digest in expected.items():assert hashlib.sha256(tar.extractfile(name).read()).hexdigest()==digest
  tmp.replace(archive)
 save(w/'history.json',dict(optimizer_step=step,storage='worker-local only; response egress approval pending',archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),bytes=archive.stat().st_size))
 # Archive verification precedes pruning. Retain latest two raw sets and all compressed archives.
 if step>=3:prune_raw(R/f'step-{step-3:05d}')
 phase('ROLLOUT_HISTORY_COMPRESSED_LOCALLY',optimizer_step=step)
if __name__=='__main__':publish(int(sys.argv[1]))
