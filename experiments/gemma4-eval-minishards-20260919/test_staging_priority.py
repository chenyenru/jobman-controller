import unittest
from types import SimpleNamespace
from controller import training_capacity_blockers
class Priority(unittest.TestCase):
 def test_staging_covers_training_without_occupying_every_slice(self):
  registry=SimpleNamespace(experiments=[SimpleNamespace(id='train',task_kind='training')])
  self.assertEqual(training_capacity_blockers([],registry,{'train':{'lifecycle':'ACTIVE'}},100),['train'])
  self.assertEqual(training_capacity_blockers([],registry,{'train':{'lifecycle':'ACTIVE'}},100,{'reserved-tpu':'train'}),[])
 def test_completed_does_not_block(self):
  registry=SimpleNamespace(experiments=[SimpleNamespace(id='train',task_kind='training')])
  self.assertEqual(training_capacity_blockers([],registry,{'train':{'lifecycle':'COMPLETED'}},100),[])
