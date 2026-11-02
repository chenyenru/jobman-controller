import json,types,unittest
from pathlib import Path
from unittest.mock import patch
import launcher as L

def done(rc,out='',err=''):return types.SimpleNamespace(returncode=rc,stdout=out,stderr=err)

class TargetLost(unittest.TestCase):
 def setUp(self):
  import tempfile;self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
  self.R=Path(self.tmp.name);(self.R/'target.json').write_text(json.dumps(dict(tpu='rebecca-x',zone='europe-west4-a',node_id='7',resource_id='r:0',ip='1.2.3.4')))
  p=patch.object(L,'R',self.R);p.start();self.addCleanup(p.stop)
  q=patch.object(L,'STATE',self.R/'launcher-state.json');q.start();self.addCleanup(q.stop)
 def lost(self,result):
  with patch.object(L.subprocess,'run',return_value=result):return L.target_lost()
 def test_states(self):
  self.assertEqual(self.lost(done(1,err='NOT_FOUND')),'NOT_FOUND')
  self.assertEqual(self.lost(done(0,json.dumps(dict(id=8,state='READY',health='HEALTHY')))),'REPLACED')
  self.assertEqual(self.lost(done(0,json.dumps(dict(id=7,state='PREEMPTED')))),'PREEMPTED/None')
  self.assertIsNone(self.lost(done(0,json.dumps(dict(id=7,state='READY',health='HEALTHY')))))
  self.assertIsNone(self.lost(done(1,err='transient')))
 def test_release_archives_target_and_waits(self):
  (self.R/'claim.json').write_text(json.dumps(dict(run_id='abc',claim_token='abc')))
  observed=[]
  store=types.SimpleNamespace(rows=lambda:[dict(run_id='abc',state='RUNNING')],observe=lambda tok,state,detail:observed.append(state))
  fake_ext=types.SimpleNamespace(ExternalRuns=lambda db:store);fake_db=types.SimpleNamespace(Database=lambda:None)
  s={'phase':'STAGING_FAILED','staging_failures':3,'target':{'tpu':'rebecca-x'}}
  with patch.dict('sys.modules',{'jobman.external':fake_ext,'jobman.database':fake_db}),patch.object(L.subprocess,'run',return_value=done(0)):
   L.release_lost_target(s,'NOT_FOUND')
  self.assertEqual(observed,['ABSENT']);self.assertEqual(s['phase'],'WAITING_FOR_CAPACITY');self.assertEqual(s['staging_failures'],0)
  self.assertFalse((self.R/'target.json').exists());self.assertFalse((self.R/'claim.json').exists())
  self.assertEqual(len(list(self.R.glob('target.json.lost-*'))),1)

if __name__=='__main__':unittest.main()
