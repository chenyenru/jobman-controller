import unittest,json,copy
from pathlib import Path
from bootstrap_runtime import requirements
class PinsTests(unittest.TestCase):
 def setUp(self):self.p=json.loads((Path(__file__).parent/'runtime-installed-provenance.json').read_text())
 def test_exact_inventory_replay(self):
  lines=requirements(self.p).splitlines();self.assertEqual(len(lines),len(self.p['distributions'])-2);self.assertIn('torch==2.11.0+cpu',lines);self.assertIn('jax==0.11.0',lines);self.assertNotIn('maxtext==0.2.4',lines)
 def test_unvalidated_python_rejected(self):
  self.p['python']='3.13.0'
  with self.assertRaises(ValueError):requirements(self.p)
 def test_duplicate_pin_rejected(self):
  self.p['distributions'].append(self.p['distributions'][0])
  with self.assertRaises(ValueError):requirements(self.p)
 def test_unpinned_reference_rejected(self):
  self.p['distributions'][0]['version']='https://other/package'
  with self.assertRaises(ValueError):requirements(self.p)
 def test_missing_core_rejected(self):
  self.p['distributions']=[r for r in self.p['distributions'] if r['name']!='jax']
  with self.assertRaises(ValueError):requirements(self.p)
if __name__=='__main__':unittest.main()
