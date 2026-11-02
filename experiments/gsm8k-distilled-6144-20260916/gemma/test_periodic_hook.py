import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from production_checkpoints import install_periodic_hook

class HookTests(unittest.TestCase):
 def setUp(self):
  self.original=Mock(return_value='metrics-written')
  self.hooks=type('Hooks',(),{'on_train_step_end':self.original})
  self.manager=Mock();self.manager._options=SimpleNamespace(enable_async_checkpointing=False)
  self.manager.save.return_value=True
  self.ctx=SimpleNamespace(train_steps=9,checkpoint_manager=self.manager,model=object(),optimizer=object())
  self.ctx.custom_checkpoint_metadata=lambda:dict(checkpoint_kind='full-model-and-optimizer',recipe_hash='r',data_hash='d',optimizer_steps=self.ctx.train_steps,consumed_microbatches=4*self.ctx.train_steps)
  self.manager.latest_step=lambda:self.ctx.train_steps
  self.publisher=Mock()
  self.callback=install_periodic_hook(self.hooks,'local','r','d',root='root',run_id='run',process_count=1,process_index=0,publisher=self.publisher)
 def step(self,n):
  self.ctx.train_steps=n
  return self.callback(self.hooks(),self.ctx,n-1,2.0)
 def test_metrics_and_publication_at_completed_update(self):
  self.assertEqual(self.step(9),'metrics-written');self.publisher.assert_not_called()
  self.step(10);self.publisher.assert_called_once();self.manager.close.assert_not_called()
  self.step(11);self.assertEqual(self.publisher.call_count,1)
 def test_duplicate_or_skipped_event_fails_before_side_effects(self):
  self.step(10)
  with self.assertRaises(ValueError):self.step(10)
  with self.assertRaises(ValueError):self.step(12)
  self.assertEqual(self.original.call_count,1);self.assertEqual(self.publisher.call_count,1)
 def test_restored_start_and_final_publication(self):
  self.step(232);self.step(233);self.publisher.assert_called_once()
 def test_publication_failure_propagates(self):
  self.publisher.side_effect=RuntimeError('durability failed')
  with self.assertRaisesRegex(RuntimeError,'durability failed'):self.step(10)
 def test_wrong_metric_index_rejected(self):
  with self.assertRaises(ValueError):self.callback(self.hooks(),self.ctx,9,2.0)
  self.original.assert_not_called();self.publisher.assert_not_called()
 def test_duplicate_install_and_wrong_topology_rejected(self):
  for count,index in [(1,0),(2,0),(1,1)]:
   with self.assertRaises(ValueError):install_periodic_hook(self.hooks,'local','r','d',root='root',run_id='run',process_count=count,process_index=index)
if __name__=='__main__':unittest.main()
