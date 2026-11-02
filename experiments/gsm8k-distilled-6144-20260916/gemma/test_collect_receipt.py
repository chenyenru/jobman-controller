import copy
import unittest
from collect_receipt import validate_attempt
from regional_checkpoint import EXPERIMENT

class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.identity={'project':'vision-mix','zone':'us-east5-b','accelerator':'v6e-8','tpu_name':'rebecca-test','generation':1}
        self.attempt={'identity':self.identity,'run_id':'run','resource_id':'slot:0','cloud_node_id':'123','cloud_create_time':'now'}
        self.run={'experiment_id':EXPERIMENT,'run_id':'run','resource_id':'slot:0','tpu_name':'rebecca-test','state':'RUNNING'}
        self.node={'state':'READY','id':'123','createTime':'now','networkEndpoints':[{}]}
    def check(self):validate_attempt(self.attempt,self.identity,self.run,self.node)
    def test_exact_identity_accepts_read_only_collection(self):self.check()
    def test_reused_name_with_new_physical_node_is_rejected(self):
        self.node['id']='456'
        with self.assertRaisesRegex(ValueError,'physical worker'):self.check()
    def test_lost_or_other_claim_is_rejected(self):
        self.run['state']='LOST'
        with self.assertRaisesRegex(ValueError,'claim identity'):self.check()
    def test_changed_topology_is_rejected(self):
        self.node['networkEndpoints'].append({})
        with self.assertRaisesRegex(ValueError,'topology'):self.check()

class FencedReadTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import Mock
        self.transport=Mock()
        self.transport.binding=dict(run_id='run',resource_id='slot',identity={'generation':1},node_id='123',created_at='now')
        self.attempt=dict(run_id='run',resource_id='slot',identity={'generation':1},cloud_node_id='123',cloud_create_time='now')
        self.transport.ssh.return_value='{"status":{},"receipt":{}}'
    def test_uses_bounded_fenced_transport(self):
        from collect_receipt import read_fenced_capture
        self.assertEqual(set(read_fenced_capture(self.attempt,self.transport)),{'status','receipt'})
        self.assertEqual(self.transport.ssh.call_args.kwargs['timeout'],60)
    def test_changed_node_never_read(self):
        from collect_receipt import read_fenced_capture
        self.attempt['cloud_node_id']='456'
        with self.assertRaises(ValueError):read_fenced_capture(self.attempt,self.transport)
        self.transport.ssh.assert_not_called()
    def test_post_read_fence_failure_propagates(self):
        from collect_receipt import read_fenced_capture
        self.transport.ssh.side_effect=ValueError('Claim changed during transport')
        with self.assertRaisesRegex(ValueError,'Claim changed'):read_fenced_capture(self.attempt,self.transport)

if __name__=='__main__':unittest.main()
