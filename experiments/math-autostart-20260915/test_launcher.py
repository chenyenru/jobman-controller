import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch,MagicMock
import launcher
class Safety(unittest.TestCase):
 def bare(self):
  a=launcher.Adapter.__new__(launcher.Adapter);a.exp='ours';a.j={'accelerator':'v4-8'};a.db=MagicMock();a.store=MagicMock();a.store.rows.return_value=[]
  self.tmp=tempfile.TemporaryDirectory();a.db.root=Path(self.tmp.name);(a.db.root/'control-board.yaml').write_text('experiments: []\n');(a.db.root/'board-resource-assignments.json').write_text('{}')
  a.db.resource_observation_identity.return_value={'accelerator':'v4-8','tpu_name':'t','zone':'z'};a.db.resource.return_value={};a.db.connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value=None
  return a
 def test_foreign_assignment_blocks(self):
  a=self.bare();(a.db.root/'board-resource-assignments.json').write_text(json.dumps({'r':{'experiment_id':'training'}}));self.assertFalse(a.eligible('r'))
 def test_foreign_yaml_blocks(self):
  a=self.bare();(a.db.root/'control-board.yaml').write_text('experiments:\n- id: training\n  assigned_resource_ids: [r]\n');self.assertFalse(a.eligible('r'))
 def test_any_existing_logical_placement_blocks(self):
  a=self.bare();a.store.rows.return_value=[{'state':'UNKNOWN','resource_id':'other','experiment_id':'ours'}];self.assertFalse(a.eligible('r'))
 def test_active_foreign_claim_blocks(self):
  a=self.bare();a.store.rows.return_value=[{'state':'RUNNING','resource_id':'r','experiment_id':'training'}];self.assertFalse(a.eligible('r'))
 def test_native_work_blocks(self):
  a=self.bare();a.db.connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value={'id':'job'};self.assertFalse(a.eligible('r'))
 def test_identity_change_blocks(self):
  a=self.bare();self.assertFalse(a.eligible('r',{'tpu_name':'old'}))
 def test_empty_candidate_can_be_probed(self):self.assertTrue(self.bare().eligible('r'))
 def test_token_budget_change_blocks(self):
  a=launcher.Adapter.__new__(launcher.Adapter);a.ref={'max_new_tokens':2048};p={'max_new_tokens':1024};p['protocol_hash']=launcher.canonical(p)
  with self.assertRaises(AssertionError):a.validate_protocol(p)
 def test_uncertain_submission_does_not_submit_twice(self):
  a=self.bare();a.family='gemma';a.claim={'run_id':'abcdef'};a.d=a.db.root;a.attempt=lambda:a.d;a.ssh=MagicMock();(a.d/'smoke-launch.json').write_text('{}');a.launch('smoke');a.ssh.assert_not_called()
 def test_completed_setup_unit_may_be_unloaded(self):
  a=self.bare();a.family='qwen';a.claim={'run_id':'abcdef','boot_id':'boot'};a.root='/worker';a.out='qwen-sft';a.d=a.db.root;a.attempt=lambda:a.d
  (a.d/'setup-launch.json').write_text(json.dumps({'at':0}))
  x={'boot_id':'boot','setup-status.json':{'run_id':'abcdef','phase':'SETUP_COMPLETE','exit_code':0},'units':{a.unit('setup'):{'LoadState':'not-found','ActiveState':'inactive'}}}
  a.rpc=lambda code:x
  self.assertEqual(a.observe(),x)
 def test_missing_setup_without_completion_stays_blocked(self):
  a=self.bare();a.family='qwen';a.claim={'run_id':'abcdef','boot_id':'boot'};a.root='/worker';a.out='qwen-sft';a.d=a.db.root;a.attempt=lambda:a.d
  (a.d/'setup-launch.json').write_text(json.dumps({'at':0}))
  a.rpc=lambda code:{'boot_id':'boot','units':{a.unit('setup'):{'LoadState':'not-found','ActiveState':'inactive'}}}
  with self.assertRaises(launcher.Blocked):a.observe()
 def test_scoring_disagreement_preserves_outputs_and_continues(self):
  a=self.bare();a.d=a.db.root;a.root='/worker';a.out='qwen-sft';a.batch=8;a.p={'protocol_hash':'hash'}
  rows=[{'index':i,'correct':False} for i in range(8)];text=''.join(json.dumps(r)+'\n' for r in rows)
  a.rpc=lambda code:{'0':text}
  def mismatch(*args):raise launcher.ScoringMismatch(json.dumps([{'index':3}]))
  a.score_rows=mismatch;a.wb_start=lambda:None;a.wb=MagicMock()
  self.assertEqual(a.sync({'qwen-sft/progress.json':{'completed':8}}),rows)
  self.assertEqual((a.d/'raw-batches/batch-0000.jsonl').read_text(),text)
  self.assertEqual((a.d/'batches/batch-0000.jsonl').read_text(),text)
  self.assertFalse(launcher.read(a.d/'scoring-disagreements/batch-0000.json')['final_score_verified'])
 def test_finalization_rejects_unresolved_scoring(self):
  a=self.bare();a.idle=MagicMock()
  def mismatch(*args):raise launcher.ScoringMismatch('unresolved')
  a.score_rows=mismatch
  with self.assertRaises(launcher.ScoringMismatch):a.finish([])
  a.idle.assert_not_called();a.store.observe.assert_not_called()
 def test_smoke_output_is_separate(self):
  for f in ['qwen','gemma']:
   s=(launcher.A/f/'bundle'/('eval_'+f+'.py')).read_text();self.assertIn("('-smoke' if '--smoke' in sys.argv else '')",s)
 def test_native_stops_and_precision_preserved(self):
  for f in ['qwen','gemma']:
   s=(launcher.A/f/'bundle'/('eval_'+f+'.py')).read_text();self.assertIn('max_target_length=4096',s);self.assertIn('max_prefill_predict_length=2048',s);self.assertIn('quantize_kvcache=false',s);self.assertIn('assert raw[:o.prompt_length]==ids[i]',s)
if __name__=='__main__':unittest.main()
