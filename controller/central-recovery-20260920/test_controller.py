import unittest
from controller import decide
class Decisions(unittest.TestCase):
 def test_paused_and_completed_preserved(self):
  for life in ['PAUSED','COMPLETED','UNREGISTERED']:
   self.assertEqual(decide('qwen3vl',life,{},False),'preserve-inactive')
 def test_failure_budget_preserved(self):
  for kind,key in [('qwen3vl','failures_without_progress'),('deepscaler','failures'),('gemma_sft_evaluation','recovery_failures')]:
   self.assertEqual(decide(kind,'ACTIVE',{key:5},False),'supervise-evaluation' if kind=='gemma_sft_evaluation' else 'dispatch-recovery')
 def test_live_recovery_never_duplicates_monitor(self):
  self.assertEqual(decide('deepscaler','ACTIVE',{},True,True),'recovery-in-progress')
 def test_active_claim_is_monitored_not_relocated(self):
  self.assertEqual(decide('qwen3vl','ACTIVE',{},True),'supervise-monitor')
 def test_targeted_failure_not_retried(self):
  self.assertEqual(decide('deepscaler','ACTIVE',{'phase':'PAUSED_RETRIES_PENDING'},False),'targeted-fix-required')
 def test_gemma_recovery_is_adopted(self):
  self.assertEqual(decide('gemma_grpo','ACTIVE',{'failures_without_progress':1},True),'supervise-gemma-grpo')
 def test_gemma_diagnosis_is_not_retried(self):
  self.assertEqual(decide('gemma_grpo','ACTIVE',{'phase':'PENDING_DIAGNOSIS'},False),'targeted-fix-required')
 def test_evaluation_keeps_own_scheduler(self):
  self.assertEqual(decide('gemma_sft_evaluation','ACTIVE',{'failures':{'80':1}},True),'supervise-evaluation')
if __name__=='__main__':unittest.main()
