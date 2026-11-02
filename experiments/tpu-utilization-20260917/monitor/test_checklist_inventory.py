import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import checklist
class InventoryTests(unittest.TestCase):
 def test_only_current_cloud_nodes_are_counted_and_old_generation_not_joined(self):
  inventory={'attempted_at':100,'zones':[{'zone':'us-central1-b','at':100,'complete':True,'nodes':[{'name':'rebecca-new','id':'2','type':'v6e-32','state':'READY'}],'requests':[{'name':'rebecca-request','state':'ACTIVE','nodes':[{'name':'rebecca-new','type':'v6e-32'}]}]}]}
  snapshot={'resources':[{'resource_id':'slot:0','tpu_name':'rebecca-old','accelerator':'v6e-32','zone':'us-central1-b','cloud_state':'NOT_FOUND','reservation':{'experiment_id':'old-training'}}]}
  with tempfile.TemporaryDirectory() as directory,patch('live_inventory.refresh',return_value=inventory),patch.object(checklist,'ROOT',Path(directory)):
   Path(directory,'status.json').write_text('{}');checklist.write(snapshot,{})
   r=json.loads(Path(directory,'checklist.json').read_text());self.assertEqual(len(r['resources']),1);self.assertEqual(len(r['requests']),1);self.assertIsNone(r['resources'][0]['owner']);self.assertNotIn('rebecca-old',Path(directory,'CHECKLIST.md').read_text());self.assertIn('rebecca-old',Path(directory,'historical-controller-slots.json').read_text())
 def test_incomplete_inventory_is_disclosed(self):
  inventory={'attempted_at':100,'zones':[{'zone':'us-central1-b','at':10,'complete':False,'error':'timeout','nodes':[],'requests':[]}]}
  with tempfile.TemporaryDirectory() as directory,patch('live_inventory.refresh',return_value=inventory),patch.object(checklist,'ROOT',Path(directory)):
   Path(directory,'status.json').write_text('{}');checklist.write({'resources':[]},{})
   self.assertIn('Inventory incomplete for us-central1-b',Path(directory,'CHECKLIST.md').read_text())
if __name__=='__main__':unittest.main()
