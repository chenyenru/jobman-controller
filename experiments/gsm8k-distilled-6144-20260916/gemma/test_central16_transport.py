import unittest
from unittest.mock import Mock
from types import SimpleNamespace
from central16_transport import bind, Transport, EXPERIMENT

class TransportTests(unittest.TestCase):
 def setUp(self):
  self.identity=dict(project='vision-mix',zone='us-central1-b',accelerator='v6e-16',tpu_name='replacement')
  self.claim=dict(experiment_id=EXPERIMENT,state='UNKNOWN',run_id='a'*32,resource_id='slot:0',tpu_name='replacement')
  self.node=dict(name='projects/vision-mix/locations/us-central1-b/nodes/replacement',state='READY',health='HEALTHY',acceleratorType='v6e-16',id='123',createTime='created',networkEndpoints=[dict(accessConfig=dict(externalIp='192.0.2.'+str(i+1))) for i in range(4)])
 def binding(self,**kw):return bind(kw.get('claim',self.claim),self.identity,kw.get('node',self.node),kw.get('runs',[self.claim]),kw.get('aliases',['tpu.123-'+str(i) for i in range(4)]),kw.get('worker',0))
 def test_current_identity_used_not_legacy_ip(self):
  b=self.binding();runner=Mock(return_value=SimpleNamespace(returncode=0,stdout='ok'))
  self.assertEqual(Transport(b,lambda:b,runner=runner).ssh('true'),'ok')
  command=runner.call_args.args[0];self.assertIn('rebecca@192.0.2.1',command);self.assertIn('StrictHostKeyChecking=yes',command)
 def test_duplicate_placement_rejected(self):
  with self.assertRaises(ValueError):self.binding(runs=[self.claim,dict(self.claim,run_id='b'*32,resource_id='slot:1')])
 def test_stale_trust_rejected(self):
  with self.assertRaises(ValueError):self.binding(aliases=['tpu.999-0'])
 def test_failed_claim_rejected(self):
  with self.assertRaises(ValueError):self.binding(claim=dict(self.claim,state='LOST'))
 def test_unhealthy_rejected(self):
  with self.assertRaises(ValueError):self.binding(node=dict(self.node,health='UNHEALTHY_MAINTENANCE'))
 def test_fenced_before_execution(self):
  b=self.binding();runner=Mock()
  with self.assertRaises(ValueError):Transport(b,lambda:{},runner=runner).ssh('true')
  runner.assert_not_called()
 def test_change_during_execution_requires_inspection(self):
  b=self.binding();check=Mock(side_effect=[b,{}]);runner=Mock(return_value=SimpleNamespace(returncode=0,stdout='ok'))
  with self.assertRaises(ValueError):Transport(b,check,runner=runner).ssh('true')
  self.assertEqual(runner.call_count,1)
 def test_wrong_region_rejected(self):
  self.identity['zone']='europe-west4-a'
  with self.assertRaises(ValueError): self.binding()
 def test_wrong_topology_rejected(self):
  self.identity['accelerator']='v6e-8'
  with self.assertRaises(ValueError): self.binding()
 def test_each_worker_gets_own_endpoint(self):
  for w in range(4):
   b=self.binding(worker=w);self.assertEqual(b['alias'],'tpu.123-'+str(w));self.assertEqual(b['address'],'192.0.2.'+str(w+1))
 def test_out_of_range_worker_rejected(self):
  for w in (-1,4,True):
   with self.assertRaises(ValueError):self.binding(worker=w)
if __name__=='__main__':unittest.main()
