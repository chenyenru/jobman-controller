import copy,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch,MagicMock
from contextlib import nullcontext
from replacement_recovery import tick

class ReplacementTests(unittest.TestCase):
 def setup_case(self):
  r={'id':'slot','queue_name':'q','tpu_name':'old','tpu':{'zone':'europe-west4-a','accelerator':'v6e-8','runtime_version':'v2-alpha-tpuv6e'}}
  c=Mock();c.state={'slot':{}};c.db.resource.return_value={'tpu_name':'old','generation':0};c.db.root=Path('/tmp')
  q={'spot':{},'state':{'state':'SUSPENDED'},'tpu':{'nodeSpec':[{'nodeId':'old','node':{'acceleratorType':'v6e-8','runtimeVersion':'v2-alpha-tpuv6e','networkConfig':{'network':'default'}}}]}}
  return c,r,q
 def pending(self):
  c,r,q=self.setup_case();c.api=Mock(side_effect=[None,q,None,None,{'name':'op'}]);tick(c,r,q)
  x=c.state['slot']['replacement'];x.pop('operation');new=copy.deepcopy(q);new['state']['state']='ACTIVE';new['tpu']['nodeSpec'][0].update(nodeId=x['new'],node=copy.deepcopy(x['node']))
  return c,r,q,x,new
 def test_create_preserves_original_and_is_durable(self):
  c,r,q=self.setup_case();c.api=Mock(side_effect=[None,q,None,None,{'name':'op'}]);result=tick(c,r,q)
  self.assertEqual(result['action'],'replacement-create');self.assertTrue(c.save.called)
  self.assertFalse(any(a.args[0]=='DELETE' for a in c.api.call_args_list));c.db.handoff_capacity_identity.assert_not_called()
 def test_pending_operation_prevents_duplicate(self):
  c,r,q,x,new=self.pending();x['operation']='op';c.api=Mock(return_value={'done':False})
  self.assertEqual(tick(c,r)['action'],'replacement-operation-pending');self.assertEqual(c.api.call_count,1)
 def test_waiting_capacity_never_handoffs_or_deletes(self):
  c,r,q,x,new=self.pending();new['state']['state']='WAITING_FOR_RESOURCES';c.api=Mock(return_value=new)
  self.assertEqual(tick(c,r)['action'],'replacement-waiting');c.db.handoff_capacity_identity.assert_not_called()
 def test_ready_handoff_precedes_cleanup(self):
  c,r,q,x,new=self.pending();c.api=Mock(side_effect=[new,{'state':'READY','acceleratorType':'v6e-8'},q,{'state':'PREEMPTED'}])
  with patch('replacement_recovery.request_lock',return_value=nullcontext()),patch('replacement_recovery.persist_target'):
   self.assertEqual(tick(c,r)['action'],'replacement-handoff')
  c.db.handoff_capacity_identity.assert_called_once();self.assertFalse(any(a.args[0]=='DELETE' for a in c.api.call_args_list))
 def test_live_original_blocks_handoff(self):
  c,r,q,x,new=self.pending();c.api=Mock(side_effect=[new,{'state':'READY','acceleratorType':'v6e-8'},q,{'state':'READY'}])
  with patch('replacement_recovery.request_lock',return_value=nullcontext()):
   with self.assertRaisesRegex(RuntimeError,'conclusively dead'):tick(c,r)
  c.db.handoff_capacity_identity.assert_not_called()
 def test_provenance_mismatch_rejected(self):
  c,r,q,x,new=self.pending();new['tpu']['nodeSpec'][0]['node']['labels']={};c.api=Mock(return_value=new)
  with self.assertRaisesRegex(RuntimeError,'provenance'):tick(c,r)
 def test_cleanup_after_handoff_checks_replacement(self):
  c,r,q,x,new=self.pending();x['phase']='cleanup';c.db.resource.return_value={'tpu_name':x['new'],'generation':1};r['tpu_name']=x['new']
  c.api=Mock(side_effect=[new,{'state':'READY','acceleratorType':'v6e-8'},q,{'state':'PREEMPTED'},{'name':'delete-op'}])
  with patch('replacement_recovery.persist_target'):
   self.assertEqual(tick(c,r)['action'],'delete-original-vm')
  self.assertEqual(c.api.call_args.args[0],'DELETE');self.assertTrue(c.api.call_args.args[1].endswith('/nodes/old'))
 def test_post_handoff_cleanup_retries_deleting_original(self):
  c,r,q,x,new=self.pending();x['phase']='cleanup';c.db.resource.return_value={'tpu_name':x['new'],'generation':1};r['tpu_name']=x['new']
  c.api=Mock(side_effect=[new,{'state':'READY','acceleratorType':'v6e-8'},q,{'state':'DELETING'},{'name':'delete-op'}])
  with patch('replacement_recovery.persist_target'):
   self.assertEqual(tick(c,r)['action'],'delete-original-vm')
  self.assertEqual(c.api.call_args.args[0],'DELETE')
 def test_deleting_node_without_terminal_request_is_not_deletable(self):
  from replacement_recovery import deletable
  self.assertFalse(deletable({'state':'DELETING'},None))
  self.assertFalse(deletable({'state':'DELETING'},{'state':{'state':'ACTIVE'}}))
  self.assertFalse(deletable({'state':'READY'},{'state':{'state':'SUSPENDED'}}))
  self.assertTrue(deletable({'state':'DELETING'},{'state':{'state':'SUSPENDED'}}))
 def test_quota_retries_same_identity(self):
  c,r,q=self.setup_case();c.api=Mock(side_effect=[None,q,None,None,RuntimeError('quota')])
  with self.assertRaisesRegex(RuntimeError,'quota'):tick(c,r,q)
  first=c.state['slot']['replacement']['new']
  c.api=Mock(side_effect=[None,q,None,None,{'name':'op'}]);tick(c,r)
  self.assertEqual(c.state['slot']['replacement']['new'],first)
 def test_crash_after_db_handoff_repairs_manifest(self):
  c,r,q,x,new=self.pending();x['phase']='handoff-intent';c.db.resource.return_value={'tpu_name':x['new'],'generation':1}
  c.api=Mock(side_effect=[new,{'state':'READY','acceleratorType':'v6e-8'},None,None])
  def repair(c,r,name):r['tpu_name']=name
  with patch('replacement_recovery.persist_target',side_effect=repair):
   self.assertEqual(tick(c,r)['action'],'replacement-complete')
  c.db.handoff_capacity_identity.assert_not_called();self.assertNotIn('replacement',c.state['slot'])
 def test_failed_candidate_can_retry_without_touching_original(self):
  c,r,q,x,new=self.pending();new['state']['state']='SUSPENDED'
  c.db.connect=MagicMock();c.db.connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value=None
  c.api=Mock(side_effect=[new,{'state':'PREEMPTED'},{'name':'delete-op'}]);result=tick(c,r)
  self.assertEqual(result['action'],'replacement-failed-cleanup')
  self.assertTrue(c.api.call_args.args[1].endswith('/nodes/'+x['new']))
  x.pop('operation');c.api=Mock(return_value=None);prior=x['new']
  self.assertEqual(tick(c,r)['action'],'replacement-retry');self.assertNotEqual(prior,x['new'])
 def test_second_preemption_preserves_ancestors(self):
  c,r,q,x,new=self.pending();x['phase']='cleanup';r['tpu_name']=x['new'];c.db.resource.return_value={'tpu_name':x['new'],'generation':1}
  new['state']['state']='SUSPENDED';c.api=Mock(side_effect=[new,{'state':'PREEMPTED'}])
  with patch('replacement_recovery.persist_target'):
   self.assertEqual(tick(c,r)['action'],'replacement-restart')
  self.assertEqual(c.state['slot']['retired_originals'],['old'])
  self.assertFalse(any(a.args[0]=='DELETE' for a in c.api.call_args_list))
 def test_full_capacity_recovery_lifecycle(self):
  from jobman.database import Database
  with tempfile.TemporaryDirectory() as directory:
   c,r,q=self.setup_case();db=Database(Path(directory))
   db.register_queue(name='q',config_path='/q',config_json='{}',config_hash='x');db.ensure_resources('q',1,user='test')
   record=db.resources('q')[0];r.update(id=record['id'],tpu_name=record['tpu_name']);q['tpu']['nodeSpec'][0]['nodeId']=r['tpu_name']
   c.db=db;c.state={r['id']:{}};oldname=r['tpu_name']
   c.api=Mock(side_effect=[None,q,None,None,{'name':'create-op'}]);self.assertEqual(tick(c,r,q)['action'],'replacement-create')
   x=c.state[r['id']]['replacement'];new=copy.deepcopy(q);new['state']['state']='ACTIVE';new['tpu']['nodeSpec'][0].update(nodeId=x['new'],node=copy.deepcopy(x['node']))
   ready={'state':'READY','acceleratorType':'v6e-8'}
   def sync(c,r,name):r['tpu_name']=name
   with patch('replacement_recovery.persist_target',side_effect=sync):
    c.api=Mock(side_effect=[{'done':True},new,ready,q,{'state':'PREEMPTED'}])
    self.assertEqual(tick(c,r)['action'],'replacement-handoff')
    self.assertEqual(db.resource(r['id'])['tpu_name'],x['new'])
    c.api=Mock(side_effect=[new,ready,q,{'state':'PREEMPTED'},{'name':'delete-vm'}]);self.assertEqual(tick(c,r)['action'],'delete-original-vm')
    c.api=Mock(side_effect=[{'done':True},new,ready,q,None,{'name':'delete-qr'}]);self.assertEqual(tick(c,r)['action'],'delete-original-request')
    c.api=Mock(side_effect=[{'done':True},new,ready,None,None]);self.assertEqual(tick(c,r)['action'],'replacement-complete')
    self.assertNotEqual(db.resource(r['id'])['tpu_name'],oldname)
