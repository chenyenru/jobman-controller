import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from production_checkpoints import due,save_and_publish
class Checkpoints(unittest.TestCase):
 def setUp(self):
  self.manager=Mock();self.manager._options=SimpleNamespace(enable_async_checkpointing=False);self.manager.save.return_value=True;self.manager.latest_step.return_value=10
  self.metadata=dict(checkpoint_kind='full-model-and-optimizer',recipe_hash='r',data_hash='d',optimizer_steps=10,consumed_microbatches=40)
  self.trainer=SimpleNamespace(train_steps=10,checkpoint_manager=self.manager,model=object(),optimizer=object(),custom_checkpoint_metadata=lambda:self.metadata);self.publisher=Mock(return_value={'optimizer_step':10})
 def call(self):return save_and_publish(self.trainer,'local','r','d',root='root',run_id='run',publisher=self.publisher)
 def test_schedule_and_final(self):
  self.assertEqual([n for n in range(1,234) if due(n)],[*range(10,231,10),233])
 def test_publish_after_save_without_close(self):
  self.assertEqual(self.call()['optimizer_step'],10);self.manager.close.assert_not_called();self.publisher.assert_called_once()
 def test_async_rejected_before_save(self):
  self.manager._options.enable_async_checkpointing=True
  with self.assertRaises(ValueError):self.call()
  self.manager.save.assert_not_called();self.publisher.assert_not_called()
 def test_failed_save_never_publishes(self):
  self.manager.save.return_value=False
  with self.assertRaises(ValueError):self.call()
  self.publisher.assert_not_called()
 def test_incomplete_metadata_rejected(self):
  self.metadata['consumed_microbatches']=39
  with self.assertRaises(ValueError):self.call()
  self.manager.save.assert_not_called()
 def test_intervening_update_skips_save(self):
  self.trainer.train_steps=11;self.assertIsNone(self.call());self.manager.save.assert_not_called()
if __name__=='__main__':unittest.main()
