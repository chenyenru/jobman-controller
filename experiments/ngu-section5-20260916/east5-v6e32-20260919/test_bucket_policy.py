import unittest,tempfile,json
from pathlib import Path
from checkpoint_policy import bucket_due,next_bucket_step,local_path,local_usable,remove_local,prunable_steps,prune_bucket,TOTAL_STEPS
class PolicyTest(unittest.TestCase):
 def test_sparse_discovery_includes_final(self):
  # Cadence history: 80 -> 10 (2026-09-21) -> 5 (2026-09-25); the final step is always durable.
  step=34;found=[]
  while (step:=next_bucket_step(step)) is not None:found.append(step)
  self.assertEqual(found,list(range(35,1000,5))+[1000])
  self.assertEqual([s for s in range(1,1001) if bucket_due(s)],list(range(5,1001,5)))
  self.assertEqual([next_bucket_step(x) for x in [59,60,61,64]],[60,65,65,65])
 def test_complete_local_identity_and_safe_reclamation(self):
  with tempfile.TemporaryDirectory() as root:
   p=local_path(root,'abc123',35);record=dict(step=35,run_id='abc123',weights=str(p/'weights'),training=str(p/'training'))
   for part in ['weights','training']:
    (p/part).mkdir(parents=True);(p/part/'_METADATA').write_text('{}')
   self.assertFalse(local_usable(root,'abc123',record))
   (p/'COMMITTED.json').write_text(json.dumps(record));self.assertTrue(local_usable(root,'abc123',record))
   self.assertFalse(local_usable(root,'different',record))
   with self.assertRaises(ValueError):remove_local(root,'different',p)
   remove_local(root,'abc123',p);self.assertFalse(local_usable(root,'abc123',record))
 def test_symlink_cannot_remove_another_run(self):
  with tempfile.TemporaryDirectory() as root:
   p=local_path(root,'abc123',35);p.parent.mkdir(parents=True)
   other=Path(root)/'keep';other.mkdir();p.symlink_to(other,target_is_directory=True)
   with self.assertRaises(ValueError):remove_local(root,'abc123',p)
   self.assertTrue(other.exists())

 def test_prunable_keeps_newest_two_every_20th_and_final(self):
  committed=[5,10,15,20,25,30,35,40,45,50,55,60,65,100,105,110]
  self.assertEqual(prunable_steps(committed),[5,10,15,20,25,30,35,40,45,55,60,65])   # keep 50,100 (every 50th) + 105,110 (newest 2)
  self.assertEqual(prunable_steps([60,65]),[])                                # never the newest two
  self.assertEqual(prunable_steps([980,985,990,995,TOTAL_STEPS,1005]),[980,985,990,995])  # final step + newest two kept
  self.assertEqual(prunable_steps([]),[])
 def test_prune_bucket_deletes_only_committed_prunable_dirs_of_this_run(self):
  class Blob:
   def __init__(s,store,name):s.store=store;s.name=name
   def exists(s,timeout=None):return s.name in s.store
   def delete(s):s.store.discard(s.name)
  class Iter(list):
   def __init__(s,items,prefixes):super().__init__(items);s.prefixes=prefixes
  class Client:
   def batch(s):
    import contextlib;return contextlib.nullcontext()
  class Bucket:
   def __init__(s,names):s.store=set(names);s.client=Client()
   def blob(s,name):return Blob(s.store,name)
   def list_blobs(s,prefix,delimiter=None):
    names=[n for n in s.store if n.startswith(prefix)]
    if delimiter:
     pre={prefix+n[len(prefix):].split(delimiter,1)[0]+delimiter for n in names if delimiter in n[len(prefix):]}
     return Iter([],sorted(pre))
    return Iter([Blob(s.store,n) for n in names],[])
  run='ngu/run-a';other='ngu/run-b'
  names=[]
  for st in [30,35,40,45,50]:
   for part in ['weights/_METADATA','training/_METADATA','COMMITTED.json']:names.append(f'{run}/step-{st:05d}/{part}')
  names+= [f'{run}/step-00055/weights/_METADATA']          # uncommitted in-progress step: untouchable
  names+= [f'{other}/step-{st:05d}/COMMITTED.json' for st in [30,35]]  # other lineage: untouchable
  b=Bucket(names)
  removed=prune_bucket(b,run,log=lambda m:None)
  self.assertEqual(removed,[30,35,40])   # 45,50 newest two (50 also a keep_every multiple); 55 uncommitted
  left={n for n in b.store if n.startswith(run+'/')}
  self.assertTrue(all(all(f'step-{st:05d}' not in n for st in [30,35,40]) for n in left))
  for st in [45,50,55]:self.assertTrue(any(f'step-{st:05d}' in n for n in left),st)
  self.assertEqual(sorted(n for n in b.store if n.startswith(other)),sorted(f'{other}/step-{st:05d}/COMMITTED.json' for st in [30,35]))
if __name__=='__main__':unittest.main()
