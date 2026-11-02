import unittest,tempfile,json,copy
from unittest.mock import patch
from pathlib import Path
import controller as c
class QueueTests(unittest.TestCase):
 def setUp(self):
  self.oldp,self.olds=c.P,c.state;self.tmp=tempfile.TemporaryDirectory();c.P=Path(self.tmp.name);c.state=dict(workers={},failures={})
 def tearDown(self):c.P,c.state=self.oldp,self.olds;self.tmp.cleanup()
 def test_unique_lease_completed_preserved_and_upload_gate(self):
  t=next(t for t in c.tasks() if t['step']==160);c.state['workers']['a']={'assignment':dict(t,lease='one'),'step':160}
  self.assertNotIn(t['key'],{x['key'] for x in c.pending()});self.assertFalse(any(x['step']==0 for x in c.pending()))
  c.state['workers']['a']['assignment']=None;c.atomic(c.results_path(t),{'rows':[]})
  self.assertNotIn(t['key'],{x['key'] for x in c.pending()})
  c.state['receipts']=[{}];self.assertTrue(any(x['step']==0 for x in c.pending()))
 def test_recorded_failures_never_remove_a_checkpoint_from_pending(self):
  c.state['failures']['160']=3;self.assertTrue(any(x['step']==160 for x in c.pending()))
  c.state['paused_steps']={'160':dict(reason='Worker exited',at=0)}
  self.assertTrue(any(x['step']==160 for x in c.pending()))
 def test_east_replacement_tracks_resource_not_old_vm_name(self):
  def node(name,zone='us-east5-b',accelerator='v6e-8'):
   return dict(name='projects/vision-mix/locations/'+zone+'/nodes/'+name,acceleratorType=accelerator)
  identities={r:dict(project='vision-mix',zone='us-east5-b',accelerator='v6e-8',tpu_name='replacement-'+str(i)) for i,r in enumerate(sorted(c.EAST_RESOURCES))}
  nodes=[node('old-vm'),node('replacement-0'),node('replacement-1'),node('unrelated')]
  with patch.object(c.STORE,'resolve_resources',return_value=identities):
   self.assertEqual(c.east_nodes(nodes),nodes[1:3])
   self.assertEqual(c.east_nodes([node('replacement-0','europe-west4-a'),node('replacement-1',accelerator='v6e-32')]),[])
  with patch.object(c.STORE,'resolve_resources',return_value={}):self.assertEqual(c.east_nodes(nodes),[])
 def test_result_rejects_wrong_lease_indexes_or_protocol(self):
  p=Path('/home/rebecca/gemma4-eval-minishards-20260919/results/160/gsm8k/batch-0000.json');r=json.loads(p.read_text());r.update(lease='one',dataset='gsm8k',start=0);job=dict(lease='one',dataset='gsm8k',start=0,step=160)
  c.validate_result(job,r)
  for change in ['lease','index','budget']:
   bad=copy.deepcopy(r)
   if change=='lease':bad['lease']='old'
   if change=='index':bad['rows'][0]['index']=8
   if change=='budget':bad['protocol']['max_new_tokens']=1024
   with self.assertRaises(AssertionError):c.validate_result(job,bad)
if __name__=='__main__':unittest.main()


def test_multihost_slice_is_dead_if_any_host_exited():
 import controller
 items=[dict(worker=i,ok=True,value=dict(active=True)) for i in range(8)]
 assert controller.merge_polls(items)['active'] is True
 items[3]['value']=dict(active=False,tail='crashed')
 assert controller.merge_polls(items)['active'] is False
 items=[dict(worker=i,ok=True,value=dict(active=True)) for i in range(7)]+[dict(worker=7,ok=False,error='ssh timeout')]
 assert controller.merge_polls(items)['active'] is True  # unreachable host: uncertain, not dead


def test_observe_absent_skips_already_fenced_claims(monkeypatch):
 import controller,types
 calls=[]
 fake=types.SimpleNamespace(rows=lambda:[{'run_id':'r1','state':'LOST'}],observe=lambda *a,**k:calls.append(a) or {'state':'UNKNOWN'})
 monkeypatch.setattr(controller,'STORE',fake)
 assert controller.observe_absent({'claim':{'run_id':'r1','claim_token':'t'}},'{}')['state']=='LOST' and calls==[]
 assert controller.observe_absent({'claim':{'run_id':'r2','claim_token':'t'}},'{}')['state']=='UNKNOWN' and len(calls)==1
