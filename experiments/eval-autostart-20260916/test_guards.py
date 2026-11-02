import unittest,tempfile,pathlib
from unittest.mock import patch
import autostart as a
class Guards(unittest.TestCase):
 def test_unapproved_does_not_contact_workers(self):
  with tempfile.TemporaryDirectory() as r,patch.object(a,'R',pathlib.Path(r)),patch.object(a,'Database') as D,patch.object(a,'ExternalRuns'),patch.object(a,'cloud') as cloud,patch.object(a,'ssh') as ssh:
   D.return_value.resource_observation_identity.return_value={'accelerator':'v6e-8','zone':'europe-west4-a'}
   result=a.tick({'slot':'test'})
   self.assertEqual(result['phase'],'APPROVAL_REQUIRED');cloud.assert_not_called();ssh.assert_not_called()
 def test_active_unknown_owner_blocks_duplicate(self):
  with patch.object(a,'ExternalRuns') as E,patch.object(a.subprocess,'run') as run:
   E.return_value.rows.return_value=[{'state':'UNKNOWN','experiment_id':'math','tpu_name':'known-tpu','zone':'europe-west4-a','claim_token':'test'}]
   run.return_value.returncode=1;run.return_value.stderr='SSH timeout'
   self.assertTrue(a.other_active(None,{'other_experiments':['math']}));E.return_value.observe.assert_not_called()
 def test_confirmed_absence_still_waits_for_fencing(self):
  with patch.object(a,'ExternalRuns') as E,patch.object(a.subprocess,'run') as run:
   E.return_value.rows.return_value=[{'state':'RUNNING','experiment_id':'math','tpu_name':'known-tpu','zone':'europe-west4-a','claim_token':'test'}]
   run.return_value.returncode=1;run.return_value.stderr='(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND: known-tpu'
   self.assertTrue(a.other_active(None,{'other_experiments':['math']}));E.return_value.observe.assert_called_once()
if __name__=='__main__':unittest.main()
