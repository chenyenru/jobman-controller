import unittest
from types import SimpleNamespace
from gemma_rollout_cache_lifecycle import wrap
class CacheLifecycle(unittest.TestCase):
 def test_generation_release_and_next_generation_restore(self):
  calls=[];e=SimpleNamespace(rollout=SimpleNamespace(_sampler=SimpleNamespace(llm=SimpleNamespace(collective_rpc=calls.append))))
  gen,sync=wrap(lambda *_:calls.append('generate'),lambda *_:calls.append('sync'),lambda:calls.append('barrier'))
  gen(e);gen(e);sync(e);gen(e)
  self.assertEqual(calls,['generate','barrier','delete_kv_cache','reinitialize_kv_cache','generate','barrier','delete_kv_cache','sync','generate','barrier','delete_kv_cache'])
 def test_failed_generation_not_marked_released(self):
  e=SimpleNamespace()
  def fail(*_):raise RuntimeError('generation failed')
  gen,_=wrap(fail,None,lambda:None)
  with self.assertRaises(RuntimeError):gen(e)
  self.assertFalse(getattr(e,'_gemma_kv_released',False))
if __name__=='__main__':unittest.main()
