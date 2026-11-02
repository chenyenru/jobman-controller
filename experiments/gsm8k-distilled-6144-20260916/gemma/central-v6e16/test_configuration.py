import importlib.util,json,os,sys,unittest
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from resolve_smoke_config_r2 import argv_from_script,check
from central_checkpoint import validate_path
class ConfigurationTests(unittest.TestCase):
 def setUp(self):
  os.environ['COT_RUN_ID']='a'*32
  self.recipe=json.loads((ROOT/'recipe.json').read_text())
  self.argv=argv_from_script((ROOT/'smoke_v6e16.sh').read_text(),0)
 def test_expanded_batch_schedule_locality(self):
  args=dict(a.split('=',1) for a in self.argv[2:] if '=' in a)
  self.assertEqual(int(args['ici_fsdp_parallelism']),16)
  self.assertEqual(16*int(args['per_device_batch_size'])*int(args['gradient_accumulation_steps']),32)
  self.assertEqual(args['steps'],'233');self.assertEqual(args['learning_rate_schedule_steps'],'233')
  self.assertEqual(args['max_target_length'],'6144')
  self.assertTrue(args['load_parameters_path'].startswith('gs://rebecca_central1/'))
  self.assertEqual(self.recipe['process_count'],4)
 def test_reject_other_region_checkpoint(self):
  with self.assertRaises(ValueError):validate_path('gs://rebecca_east5/afterpretraining/sft-gsm8k/gemma4-cot6144-central-v6e16/x')
 def test_approved_checkpoint_path(self):
  validate_path('gs://rebecca_central1/afterpretraining/sft-gsm8k/gemma4-cot6144-central-v6e16/x')
if __name__=='__main__':unittest.main()
