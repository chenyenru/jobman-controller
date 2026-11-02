import json,os,unittest
from importlib import reload
import instance_retry
from instance_retry import select,permitted
class RetryTest(unittest.TestCase):
 def test_recorded_failures_never_block(self):
  s={'failures_without_progress':4};self.assertTrue(permitted(s,{'id':1}))
  s['failures_without_progress']=5;self.assertTrue(permitted(s,{'id':1}))
  s['failures_without_progress']=99;self.assertTrue(permitted(s,{'id':1,'name':'renamed'}))
 def test_budget_still_counted_per_instance(self):
  s={'failures_without_progress':5};self.assertEqual(select(s,{'id':1}),5)
  self.assertEqual(select(s,{'id':2,'name':'same-name'}),0)
  self.assertEqual(select(s,{'id':1}),5)
 def test_progress_reset(self):
  s={'failures_without_progress':5};select(s,{'id':1});s['failures_without_progress']=0
  self.assertTrue(permitted(s,{'id':1}))
 def test_unknown_identity_rejected(self):
  with self.assertRaises(ValueError):permitted({}, {'name':'reused'})
 def test_serialized_budget(self):
  s={'failures_without_progress':5};select(s,{'id':1})
  self.assertEqual(select(json.loads(json.dumps(s)),{'id':1}),5)
 def test_cap_restorable_by_env(self):
  os.environ['JOBMAN_RETRY_LIMIT']='5'
  try:
   m=reload(instance_retry)
   self.assertTrue(m.permitted({'failures_without_progress':4},{'id':1}))
   self.assertFalse(m.permitted({'failures_without_progress':5},{'id':1}))
  finally:
   os.environ.pop('JOBMAN_RETRY_LIMIT');reload(instance_retry)
