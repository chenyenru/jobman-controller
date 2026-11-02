import unittest,tempfile
from pathlib import Path
from unittest.mock import Mock,patch
import discover_v6e8 as m
class Registration(unittest.TestCase):
 def test_new_idle_inventory_registration_validates_without_provision(self):
  db=Mock();c=Mock();c.execute.return_value=[]
  db.connect.return_value.__enter__=Mock(return_value=c);db.connect.return_value.__exit__=Mock(return_value=False)
  n=dict(name='projects/vision-mix/locations/us-central1-b/nodes/rebecca-test-v6e8',acceleratorType='v6e-8')
  with tempfile.TemporaryDirectory() as d,patch.object(m,'P',Path(d)),patch('jobman.database.Database',return_value=db):m.register([n])
  db.register_queue.assert_called_once();db.ensure_resources.assert_called_once();db.replace_absent_resource_identity.assert_called_once()
  self.assertEqual(db.mark_queue.call_args.args[1],'STOPPED')
  import json
  config=json.loads(db.register_queue.call_args.kwargs['config_json']);self.assertEqual(config['resource_index_start'],1)
 def test_canonical_replacement_is_not_registered_twice(self):
  db=Mock();c=Mock();c.execute.return_value=[]
  db.connect.return_value.__enter__=Mock(return_value=c);db.connect.return_value.__exit__=Mock(return_value=False)
  n=dict(name='projects/vision-mix/locations/us-east5-b/nodes/rebecca-replacement',labels={'jobman-recovery':'id'})
  with patch('jobman.database.Database',return_value=db):m.register([n])
  db.register_queue.assert_not_called()
