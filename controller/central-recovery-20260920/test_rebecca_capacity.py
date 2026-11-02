import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import rebecca_capacity
from rebecca_capacity import matches,usable,register_nodes,inflight_replacements

def node_row(name,zone='us-east5-b',labels=None):
 return {'node':{'name':f'projects/p/locations/{zone}/nodes/{name}','acceleratorType':'v6e-32',
                 'state':'CREATING','labels':labels or {}}}

class FakeConnection:
 def __init__(self,rows):self.rows=rows
 def __enter__(self):return self
 def __exit__(self,*a):return False
 def execute(self,*a,**k):return self
 def fetchall(self):return self.rows
class FakeDB:
 def __init__(self,*a,**k):self.calls=[]
 def connect(self):return FakeConnection([])
 def register_queue(self,**k):self.calls.append(('register_queue',k))
 def mark_queue(self,*a):self.calls.append(('mark_queue',a))
 def ensure_resources(self,*a,**k):self.calls.append(('ensure_resources',a))
 def replace_absent_resource_identity(self,rid,name):self.calls.append(('replace_absent_resource_identity',rid,name))
class FakeQueueConfig:
 @staticmethod
 def model_validate(q):return FakeQueueConfig()
 def model_dump_json(self):return '{}'

class DiscoverySafety(unittest.TestCase):
 def test_name_scope_not_registration(self):
  self.assertTrue(matches({'name':'projects/p/locations/z/nodes/new-rebecca-capacity','acceleratorType':'v6e-32'}))
  self.assertFalse(matches({'name':'projects/p/locations/z/nodes/tpuswarm-other','acceleratorType':'v6e-32'}))
  self.assertFalse(matches({'name':'rebecca-small','acceleratorType':'v6e-8'}))
 def test_requires_all_eight_idle(self):
  r={'node':{'state':'READY','health':'HEALTHY'},'workers':[{'idle':True} for _ in range(8)]};self.assertTrue(usable(r))
  r['workers'][7]={'error':'SSH timeout'};self.assertFalse(usable(r))
  r['workers'][7]={'idle':False,'busy':True};self.assertFalse(usable(r))
  r['workers'].pop();self.assertFalse(usable(r))
 def test_preempted_never_eligible(self):
  self.assertFalse(usable({'node':{'state':'PREEMPTED','health':'HEALTHY'},'workers':[{'idle':True}]*8}))

 def test_labeled_node_still_deferred_while_actively_reserved(self):
  row=node_row('claimed-by-stopturn',labels={'jobman-recovery':'abc123'})
  with patch('jobman.database.Database',FakeDB),patch('jobman.config.QueueConfig',FakeQueueConfig):
   out=register_nodes([row],reservations=lambda:{'claimed-by-stopturn':'gemma_grpo_stopturn4096'},inflight=lambda:{})
  self.assertEqual(out[0].get('registration_deferred'),'Capacity controller owns replacement handoff')
  self.assertNotIn('resource_id',out[0])

 def test_labeled_node_deferred_while_an_inflight_replacement_candidate(self):
  # 2026-09-24 deadlock: registering a candidate the queue-recovery loop still owns makes its own
  # failed-candidate cleanup refuse to delete it ("registered elsewhere"), so the slot never issues
  # a fresh request. reservations() cannot see these -- no workload controller is staging yet.
  for name in ('candidate-in-flight','original-being-released'):
   row=node_row(name,labels={'jobman-recovery':'abc123'})
   with patch('jobman.database.Database',FakeDB),patch('jobman.config.QueueConfig',FakeQueueConfig):
    out=register_nodes([row],reservations=lambda:{},
                       inflight=lambda:{'candidate-in-flight':'us-east5-v6e32-five-20260914:0',
                                        'original-being-released':'us-east5-v6e32-five-20260914:0'})
   self.assertEqual(out[0].get('registration_deferred'),'Capacity controller owns replacement handoff',name)
   self.assertNotIn('resource_id',out[0])

 def test_inflight_view_covers_candidate_and_original_but_not_completed_handoffs(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'journal.json'
   p.write_text(json.dumps({
    'us-east5-v6e32-five-20260914:0':{'replacement':{'old':'releasing-a','new':'candidate-a'},
                                      'replacement_history':[{'old':'gone-1','new':'gone-2'}]},
    'east5-v5p32-extra-20260915:0':{'replacement_history':[{'old':'done-1','new':'done-2'}]}}))
   self.assertEqual(inflight_replacements(p),
                    {'releasing-a':'us-east5-v6e32-five-20260914:0','candidate-a':'us-east5-v6e32-five-20260914:0'})
  self.assertEqual(inflight_replacements(Path(d)/'absent.json'),{})

 def test_labeled_node_registers_once_no_longer_actively_reserved(self):
  # 2026-09-24: a jobman-recovery label is set once at node creation and never cleared, so a node
  # stopturn's controller abandoned (preempted/maintenance) used to stay invisible to every other
  # workload's capacity discovery forever. It must become registrable once nothing currently active
  # is staging on it, per the live reservations() view -- not stay excluded just because the label exists.
  row=node_row('abandoned-by-stopturn',labels={'jobman-recovery':'abc123'})
  with tempfile.TemporaryDirectory() as d, \
       patch('jobman.database.Database',FakeDB),patch('jobman.config.QueueConfig',FakeQueueConfig), \
       patch.object(rebecca_capacity,'ROOT',Path(d)):
   out=register_nodes([row],reservations=lambda:{},inflight=lambda:{})
  self.assertNotIn('registration_deferred',out[0])
  self.assertIn('resource_id',out[0])

 def test_reservations_only_consulted_when_a_labeled_unknown_node_is_seen(self):
  calls=[]
  def reservations():calls.append(1);return {}
  def inflight():calls.append(1);return {}
  with tempfile.TemporaryDirectory() as d, \
       patch('jobman.database.Database',FakeDB),patch('jobman.config.QueueConfig',FakeQueueConfig), \
       patch.object(rebecca_capacity,'ROOT',Path(d)):
   register_nodes([node_row('plain-node')],reservations=reservations,inflight=inflight)
  self.assertEqual(calls,[])
if __name__=='__main__':unittest.main()
