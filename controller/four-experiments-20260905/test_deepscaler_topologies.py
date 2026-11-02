"""Every DeepScaleR TPU type is dispatchable and keeps the fixed 8-group batch."""
import sys,unittest
sys.path.insert(0,'/home/rebecca/ngu-section5-20260916/east5-v6e32-20260919')
import deepscaler_recovery as d
from topology import topology

class Topologies(unittest.TestCase):
 def test_hosts_match_layouts(self):
  for acc,hosts in d.HOSTS.items():
   t=topology(acc);self.assertEqual(t['workers'],hosts,acc)
   self.assertEqual(t['devices']*t['per_device_batch_size'],8,acc);self.assertEqual(t['data']*t['tensor'],t['devices'],acc)
 def test_v5p64_eligible(self):
  ident=dict(project='vision-mix',zone='us-east5-a',accelerator='v5p-64')
  node=dict(state='READY',health='HEALTHY',networkEndpoints=[{}]*8)
  self.assertTrue(d.eligible('east5-v5p64-extra-20260915:0',ident,node,prior={}))
  self.assertFalse(d.eligible('x',ident,dict(node,networkEndpoints=[{}]*4),prior={}))

if __name__=='__main__':unittest.main()
