import unittest
from unittest.mock import Mock
from recover_europe import EuropeRecovery,TARGETS
class EuropeContracts(unittest.TestCase):
 def test_exact_targets(self):
  self.assertEqual(len(TARGETS),2)
  self.assertNotIn('europe-west4-a-v6e8-extra2-20260913:0',TARGETS)
 def test_create_preserves_each_accelerator(self):
  for accelerator in ['v6e-8','v6e-16']:
   x=EuropeRecovery.__new__(EuropeRecovery);x.state={};x.api=Mock(return_value=None);x.guard=Mock();x.owners=Mock(return_value=False);x.operation=Mock(return_value={'action':'create'})
   r={'id':'slot','tpu_name':'exact-name','tpu':{'zone':'europe-west4-a','accelerator':accelerator,'runtime_version':'v2-alpha-tpuv6e'}}
   x.tick(r);payload=x.operation.call_args.kwargs['json'];spec=payload['tpu']['nodeSpec'][0]
   self.assertEqual(spec['nodeId'],'exact-name');self.assertEqual(spec['node']['acceleratorType'],accelerator);self.assertTrue(spec['parent'].endswith('/europe-west4-a'))
if __name__=='__main__':unittest.main()
