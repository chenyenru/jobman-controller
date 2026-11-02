import unittest
from pathlib import Path
from resolve_smoke_config import argv_from_script
class ArgumentsTests(unittest.TestCase):
 def setUp(self):self.text=(Path(__file__).parent/'smoke_v6e8.sh').read_text()
 def test_actual_cli_preserved(self):
  a=argv_from_script(self.text,0);self.assertIn('steps=233',a);self.assertIn('gradient_accumulation_steps=4',a);self.assertIn('max_target_length=6144',a);self.assertFalse(any('$' in x for x in a))
 def test_restore_path_distinct(self):
  a=argv_from_script(self.text,1);self.assertTrue(any(x.endswith('/restore-step1') for x in a));self.assertIn('run_name=gemma4-cot6144-restore1-20260917',a)
 def test_unknown_variable_rejected(self):
  with self.assertRaises(KeyError):argv_from_script(self.text.replace('$conversion','$unknown'),0)
 def test_other_entry_rejected(self):
  with self.assertRaises(ValueError):argv_from_script(self.text.replace('run_train.py','other.py'),0)
 def test_unsupported_restore_rejected(self):
  with self.assertRaises(ValueError):argv_from_script(self.text,2)
if __name__=='__main__':unittest.main()
