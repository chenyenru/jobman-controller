import contextlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
import corrected_launcher as c

class GuardedEntry(unittest.TestCase):
 def run_case(self,kind):
  with tempfile.TemporaryDirectory() as tmp,contextlib.ExitStack() as stack:
   old=Path(tmp)/'old';old.mkdir();new=Path(tmp)/'new';new.mkdir()
   original=json.dumps({'cloud_node_id':'old','worker_evidence':[]})
   (old/'status.json').write_text(original);(old/'dispatched').write_text('immutable')
   if kind=='existing':(new/'status.json').write_text(json.dumps({'run_id':'newrun','phase':'DISPATCHING'}))
   stack.enter_context(patch.object(c,'OLD_DIR',old));stack.enter_context(patch.object(c,'NEW_DIR',new))
   db=MagicMock();db.resource_observation_identity.return_value={'tpu_name':'replacement'}
   stack.enter_context(patch('jobman.database.Database',return_value=db));stack.enter_context(patch('jobman.external.ExternalRuns'))
   stack.enter_context(patch.object(c,'prepare',return_value={'retired_run_ids':['oldrun'],'candidate_manifest_sha256':'digest'}))
   stack.enter_context(patch.object(c.recovery,'validate_scope'))
   describe=stack.enter_context(patch.object(c.launch,'describe',return_value={'id':'old' if kind=='same' else 'new'}))
   trust=stack.enter_context(patch.object(c.launch,'_known_host_aliases',return_value=['known']))
   if kind=='trust':trust.side_effect=ValueError('missing trust')
   dispatch=stack.enter_context(patch.object(c.launch,'main'))
   if kind in {'same','trust'}:
    with self.assertRaises((ValueError,RuntimeError)):c.main(True)
   else:c.main(False)
   dispatch.assert_not_called();self.assertEqual((old/'status.json').read_text(),original);self.assertEqual((old/'dispatched').read_text(),'immutable')
   self.assertFalse((new/'status.json').exists() if kind!='existing' else False)
   if kind=='existing':describe.assert_not_called()
 def test_readonly_no_dispatch(self):self.run_case('readonly')
 def test_existing_attempt_no_redispatch(self):self.run_case('existing')
 def test_old_node_rejected(self):self.run_case('same')
 def test_no_trust_bootstrap(self):self.run_case('trust')
if __name__=='__main__':unittest.main()
