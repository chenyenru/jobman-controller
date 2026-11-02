import unittest
from inspect_setup import classify
class InspectionTests(unittest.TestCase):
 def evidence(self):return {'owner':{'run_id':'a'},'status':{'run_id':'a','phase':'RUNTIME_INSTALLED_NOT_TPU_VALIDATED','exit_code':0,'at':123},'unit':{'ActiveState':'inactive','Result':'success'}}
 def test_complete_preserves_progress_time(self):
  e=self.evidence();self.assertEqual(classify(e,'a'),'SETUP_COMPLETE_NOT_TPU_VALIDATED');self.assertEqual(e['status']['at'],123)
 def test_old_success_does_not_hide_failed_unit(self):
  e=self.evidence();e['unit']['ActiveState']='failed';self.assertEqual(classify(e,'a'),'SETUP_FAILED')
 def test_missing_owner_is_not_healthy(self):
  e=self.evidence();e.pop('owner')
  with self.assertRaises(ValueError):classify(e,'a')
if __name__=='__main__':unittest.main()
