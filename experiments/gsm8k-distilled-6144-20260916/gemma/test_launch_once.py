import concurrent.futures,json,tempfile,unittest
from pathlib import Path
from launch_once import validate_binding,reserve_marker,EXPERIMENT

class DispatchTests(unittest.TestCase):
 def setUp(self):
  self.identity=dict(zone='us-east5-b',project='vision-mix',accelerator='v6e-8',tpu_name='exact')
  self.attempt=dict(experiment_id=EXPERIMENT,identity=self.identity,run_id='a'*32,resource_id='slot:0',cloud_node_id='123',cloud_create_time='creation',restore_step=0)
  self.evidence={k:self.attempt[k] for k in ('identity','run_id','resource_id','cloud_node_id','cloud_create_time')}
  self.env=dict(TPU_NAME='exact',EXPECTED_TPU='exact',TPU_ZONE='us-east5-b',TPU_WORKER_COUNT='1')
 def test_exact_binding(self):self.assertEqual(validate_binding(self.attempt,self.evidence,self.env),0)
 def test_changed_physical_claim_rejected(self):
  for key in ('run_id','resource_id','cloud_node_id','cloud_create_time','identity'):
   with self.subTest(key=key),self.assertRaises(ValueError):validate_binding(self.attempt,dict(self.evidence,**{key:'changed'}),self.env)
 def test_wrong_restore_phase_rejected(self):
  with self.assertRaises(ValueError):validate_binding(self.attempt,self.evidence,dict(self.env,COT_EXPECTED_RESTORE_STEP='1'))
 def test_concurrent_marker_has_one_winner(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'dispatch.json'
   def attempt(i):
    try:reserve_marker(p,dict(winner=i));return True
    except FileExistsError:return False
   with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(attempt,range(16)))
   self.assertEqual(sum(results),1);self.assertIn(json.loads(p.read_text())['winner'],range(16))

if __name__=='__main__':unittest.main()
