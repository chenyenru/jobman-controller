import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
from contextlib import nullcontext,contextmanager
import test_replacement_recovery as fixtures
from replacement_recovery import tick
from concurrent_recovery import ensure_cleanup,cleanup_step,save_slots

class ConcurrentTests(unittest.TestCase):
 def test_retry_cadence_only_slows_already_accepted_requests(self):
  from concurrent_recovery import retry_interval
  self.assertEqual(retry_interval({'action':'blocked'}),2)
  self.assertEqual(retry_interval({'action':'blocked','error':'429: quota'}),2)
  core="429: {\"message\": \"Quota limit 'TPUV5PPreemptiblePerProjectPerZoneForTPUAPI' has been exceeded. Limit: 1536 in zone us-east5-a.\"}"
  self.assertEqual(retry_interval({'action':'blocked','error':core},'east5-v5p64-extra-20260915:0'),15)
  self.assertEqual(retry_interval({'action':'blocked','error':core},'other:0'),90)
  rate="429: Quota limit 'ReadRequestsPerMinutePerProject' has been exceeded"
  self.assertEqual(retry_interval({'action':'blocked','error':rate},'east5-v5p64-extra-20260915:0'),2)
  self.assertEqual(retry_interval({'action':'replacement-create'}),2)
  self.assertEqual(retry_interval({'action':'monitor'}),30)
  self.assertEqual(retry_interval({'action':'replacement-waiting'}),30)
 def test_api_budget_is_shared_between_callers(self):
  from concurrent_recovery import pace_api
  with tempfile.TemporaryDirectory() as d,patch('concurrent_recovery.ROOT',Path(d)),patch('concurrent_recovery.time.time',return_value=100),patch('concurrent_recovery.time.sleep') as sleep:
   pace_api();pace_api()
   self.assertAlmostEqual(sleep.call_args.args[0],0.5)
 def test_stale_reservation_after_reboot_does_not_stall(self):
  from concurrent_recovery import pace_api
  with tempfile.TemporaryDirectory() as d,patch('concurrent_recovery.ROOT',Path(d)),patch('concurrent_recovery.time.time',return_value=100),patch('concurrent_recovery.time.sleep') as sleep:
   (Path(d)/'recovery-api-pacing.lock').write_text('1751969.75')
   pace_api()
   self.assertEqual(sleep.call_args.args[0],0)
 def case(self):
  c,r,q=fixtures.ReplacementTests().setup_case();c.concurrent_enabled={'slot'}
  return c,r,q
 def test_first_post_precedes_cleanup_even_when_quota_rejected(self):
  c,r,q=self.case();events=[]
  def api(method,*args,**kwargs):
   if method=='POST':events.append('post');raise RuntimeError('quota')
   if args[0].endswith('/queuedResources/old'):return q
   return None
  c.api=api
  def cleanup(c,r,x):
   if x.get('submission_attempted_at'):events.append('cleanup')
   return False
  with patch('concurrent_recovery.ensure_cleanup',side_effect=cleanup):
   with self.assertRaisesRegex(RuntimeError,'quota'):tick(c,r,q)
  self.assertEqual(events,['post','cleanup'])
  self.assertIn('submission_attempted_at',c.state['slot']['replacement'])
 def test_cleanup_is_separate_and_not_duplicated(self):
  c,r,q=self.case();x={'label':'test','old':'old','generation':0}
  with tempfile.TemporaryDirectory() as d,patch('concurrent_recovery.ROOT',Path(d)),patch('concurrent_recovery.CTX.Process') as proc:
   self.assertFalse(ensure_cleanup(c,r,x));proc.assert_not_called()
   x['submission_attempted_at']=1
   ensure_cleanup(c,r,x);ensure_cleanup(c,r,x)
   proc.assert_called_once();proc.return_value.start.assert_called_once()
   self.assertTrue(proc.call_args.kwargs['daemon'])
 def test_cleanup_blocks_owner_and_live_vm(self):
  c,r,q=self.case();x={'label':'t','old':'old','generation':0};state={}
  with tempfile.TemporaryDirectory() as d,patch('concurrent_recovery.ROOT',Path(d)),patch('concurrent_recovery.request_lock',return_value=nullcontext()):
   c.guard.side_effect=RuntimeError('owner')
   with self.assertRaisesRegex(RuntimeError,'owner'):cleanup_step(c,r,x,state)
   c.api.assert_not_called();c.guard.side_effect=None
   c.api.side_effect=[q,{'state':'READY'}]
   with self.assertRaisesRegex(RuntimeError,'terminal'):cleanup_step(c,r,x,state)
   self.assertFalse(any(a.args[0]=='DELETE' for a in c.api.call_args_list))
 def test_cleanup_tracks_operation_without_blocking_request_journal(self):
  c,r,q=self.case();x={'label':'t','old':'old','generation':0};state={}
  with tempfile.TemporaryDirectory() as d,patch('concurrent_recovery.ROOT',Path(d)),patch('concurrent_recovery.request_lock',return_value=nullcontext()):
   c.api.side_effect=[q,{'state':'PREEMPTED'}];c.api_reserved.return_value={'name':'delete-op'}
   cleanup_step(c,r,x,state);self.assertEqual(state['operation'],'delete-op')
   self.assertEqual(c.api_reserved.call_args.args[:2],('DELETE','projects/vision-mix/locations/europe-west4-a/nodes/old'))
   c.api.reset_mock();c.api.side_effect=[{'done':False}]
   cleanup_step(c,r,x,state);self.assertEqual(c.api.call_count,1)
   c.save.assert_not_called()
 def locked_case(self):
  c,r,q=self.case();held=[]
  @contextmanager
  def lock(root):
   held.append(True)
   try:yield
   finally:held.pop()
  def unlocked(*a,**k):
   self.assertFalse(held,'paced/slow cloud work under the board lock')
  return c,r,q,held,lock,unlocked
 def test_cleanup_never_paces_or_reads_cloud_under_board_lock(self):
  c,r,q,held,lock,unlocked=self.locked_case();x={'label':'t','old':'old','generation':0};state={}
  responses=iter([q,{'state':'PREEMPTED'}])
  def api(*a,**k):unlocked();return next(responses)
  c.api.side_effect=api;c.reserve_api.side_effect=unlocked
  c.guard.side_effect=lambda r,restart=True:self.assertTrue(restart or held)
  def delete(*a,**k):self.assertTrue(held);return {'name':'delete-op'}
  c.api_reserved.side_effect=delete
  with tempfile.TemporaryDirectory() as d,patch('concurrent_recovery.ROOT',Path(d)),patch('concurrent_recovery.request_lock',side_effect=lock):
   cleanup_step(c,r,x,state)
  self.assertEqual(state['operation'],'delete-op');c.reserve_api.assert_called_once()
  self.assertEqual(c.guard.call_args_list[-1].kwargs,{'restart':False})
 def test_stale_evidence_is_reread_instead_of_deleting(self):
  c,r,q=self.case();x={'label':'t','old':'old','generation':0};state={}
  c.api.side_effect=[q,{'state':'PREEMPTED'}]
  with tempfile.TemporaryDirectory() as d,patch('concurrent_recovery.ROOT',Path(d)),patch('concurrent_recovery.request_lock',return_value=nullcontext()),\
       patch('concurrent_recovery.time.monotonic',side_effect=[0,1000]):
   with self.assertRaisesRegex(RuntimeError,'expired'):cleanup_step(c,r,x,state)
  c.api_reserved.assert_not_called();self.assertNotIn('intent',state)
 def test_generation_change_under_lock_blocks_delete(self):
  c,r,q=self.case();x={'label':'t','old':'old','generation':0};state={}
  c.api.side_effect=[q,{'state':'PREEMPTED'}]
  c.db.resource.side_effect=[{'tpu_name':'old','generation':0},{'tpu_name':'old','generation':1}]
  with tempfile.TemporaryDirectory() as d,patch('concurrent_recovery.ROOT',Path(d)),patch('concurrent_recovery.request_lock',return_value=nullcontext()):
   with self.assertRaisesRegex(RuntimeError,'generation'):cleanup_step(c,r,x,state)
  c.api_reserved.assert_not_called()
 def test_candidate_retries_share_one_cleanup_worker_per_original(self):
  c,r,q=self.case();x={'label':'a','old':'old','generation':0,'submission_attempted_at':1}
  with tempfile.TemporaryDirectory() as d,patch('concurrent_recovery.ROOT',Path(d)),patch('concurrent_recovery.CTX.Process') as proc:
   proc.return_value.is_alive.return_value=True
   self.assertFalse(ensure_cleanup(c,r,x))
   # A failed candidate is retried under a new label for the same original.
   x.update(failed_names=['old-ra'],new='old-rb',label='b')
   self.assertFalse(ensure_cleanup(c,r,x));proc.assert_called_once()
   # Completion recorded under the earlier label releases the original.
   (Path(d)/'cleanup-a.json').write_text(json.dumps({'done':True}))
   self.assertTrue(ensure_cleanup(c,r,x));self.assertTrue(x['original_released'])
   # A new generation is a different original and gets its own worker.
   y={'label':'c','old':'old-rb','generation':1,'submission_attempted_at':1}
   ensure_cleanup(c,r,y);self.assertEqual(proc.call_count,2)
 def test_finished_cleanup_workers_are_reaped(self):
  c,r,q=self.case();x={'label':'a','old':'old','generation':0,'submission_attempted_at':1}
  with tempfile.TemporaryDirectory() as d,patch('concurrent_recovery.ROOT',Path(d)),patch('concurrent_recovery.CTX.Process') as proc:
   proc.return_value.is_alive.return_value=True
   ensure_cleanup(c,r,x)
   # The worker finishes; completion returns early but must still join it.
   proc.return_value.is_alive.return_value=False
   (Path(d)/'cleanup-a.json').write_text(json.dumps({'done':True}))
   self.assertTrue(ensure_cleanup(c,r,x))
   proc.return_value.join.assert_called_once();self.assertEqual(c._cleanup_workers,{})
 def test_handoff_reads_cloud_before_board_lock(self):
  c,r,q,x,new=fixtures.ReplacementTests().pending();held=[]
  @contextmanager
  def lock(root):
   held.append(True)
   try:yield
   finally:held.pop()
  responses=iter([new,{'state':'READY','acceleratorType':'v6e-8'},q,{'state':'PREEMPTED'}])
  def api(*a,**k):self.assertFalse(held);return next(responses)
  c.api=Mock(side_effect=api)
  def handoff(*a):self.assertTrue(held);return 1
  c.db.handoff_capacity_identity.side_effect=handoff
  with patch('replacement_recovery.request_lock',side_effect=lock),patch('replacement_recovery.persist_target'):
   self.assertEqual(tick(c,r)['action'],'replacement-handoff')
  c.db.handoff_capacity_identity.assert_called_once();self.assertEqual(c.guard.call_args_list[-1].kwargs,{'restart':False})
 def test_guard_never_restarts_supervisor_under_lock(self):
  from recover_all_ongoing import AllOngoingRecovery
  fake=Mock();fake.db.queue.return_value={'name':'q','status':'RUNNING','supervisor_pid':1,'config_path':'/none'}
  with patch('recover_all_ongoing.supervisor_alive',return_value=False),patch('recover_all_ongoing.restart_supervisor',return_value='restarted') as restart:
   with self.assertRaisesRegex(RuntimeError,'board-lock fence'):AllOngoingRecovery.guard(fake,{'queue_name':'q'},restart=False)
   restart.assert_not_called()
   with self.assertRaisesRegex(RuntimeError,'was dead'):AllOngoingRecovery.guard(fake,{'queue_name':'q'})
   restart.assert_called_once()
 def test_failed_delete_leaving_node_deleting_is_retried(self):
  c,r,q=self.case();x={'label':'t','old':'old','generation':0};state={'operation':'delete-op'}
  c.api.side_effect=[{'done':True,'error':{'code':13}}]
  with tempfile.TemporaryDirectory() as d,patch('concurrent_recovery.ROOT',Path(d)),patch('concurrent_recovery.request_lock',return_value=nullcontext()):
   with self.assertRaisesRegex(RuntimeError,'operation failed'):cleanup_step(c,r,x,state)
   c.api.side_effect=[q,{'state':'DELETING'}];c.api_reserved.return_value={'name':'delete-op-2'}
   cleanup_step(c,r,x,state)
  self.assertEqual(state['operation'],'delete-op-2');self.assertEqual(state['intent'],'delete-vm')
 def test_deleting_node_with_live_request_is_preserved(self):
  c,r,q=self.case();x={'label':'t','old':'old','generation':0};state={}
  live=copy.deepcopy(q);live['state']['state']='ACTIVE'
  c.api.side_effect=[live,{'state':'DELETING'}]
  with tempfile.TemporaryDirectory() as d,patch('concurrent_recovery.ROOT',Path(d)),patch('concurrent_recovery.request_lock',return_value=nullcontext()):
   with self.assertRaisesRegex(RuntimeError,'not terminal'):cleanup_step(c,r,x,state)
  c.api_reserved.assert_not_called()
 def test_worker_save_preserves_other_slots(self):
  c,r,q=self.case();c.resources=[r];c.state={'slot':{'new':1},'other':{'stale':1}}
  with tempfile.TemporaryDirectory() as d,patch('concurrent_recovery.ROOT',Path(d)):
   c.state_path=Path(d)/'journal.json';c.state_path.write_text(json.dumps({'other':{'fresh':2}}))
   save_slots(c);saved=json.loads(c.state_path.read_text())
   self.assertEqual(saved,{'slot':{'new':1},'other':{'fresh':2}})
 def test_active_replacement_waits_for_cleanup_before_handoff(self):
  c,r,q,x,new=fixtures.ReplacementTests().pending();c.concurrent_enabled={'slot'};x['submission_attempted_at']=1
  c.api.side_effect=[new,{'state':'READY','acceleratorType':'v6e-8'}]
  with patch('concurrent_recovery.ensure_cleanup',return_value=False):
   self.assertEqual(tick(c,r)['action'],'replacement-awaiting-concurrent-cleanup')
  c.db.handoff_capacity_identity.assert_not_called()

if __name__=='__main__':unittest.main()
