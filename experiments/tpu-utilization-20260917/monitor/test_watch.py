import unittest
import json,tempfile
from pathlib import Path
from unittest.mock import patch
import watch
from watch import should_dispatch, all_complete, fingerprint, PRIMARY

class PolicyTests(unittest.TestCase):
    def data(self):
        return {'experiments':[{'id':i,'activity':'ACTIVE_PROCESS','progress':{'completed':4,'observed_at':1},'resource_id':'slot'} for i in PRIMARY], 'ready_resources':[]}
    def test_timestamps_and_single_steps_do_not_spam(self):
        d=self.data(); first=fingerprint(d)
        for e in d['experiments']:e['progress'].update(completed=5,observed_at=99)
        self.assertEqual(first,fingerprint(d))
    def test_periodic_management_and_debounce(self):
        d=self.data(); last={'fingerprint':fingerprint(d),'dispatched_at':1000}
        self.assertFalse(should_dispatch(d,last,1400))
        self.assertTrue(should_dispatch(d,last,1900))
        d['experiments'][0]['resource_id']='new-slot'
        self.assertFalse(should_dispatch(d,last,1100))
        self.assertTrue(should_dispatch(d,last,1400))
    def test_missing_experiments_are_not_complete(self):
        self.assertFalse(all_complete({'experiments':[]}))
        d=self.data()
        for e in d['experiments']:e['activity']='COMPLETED'
        self.assertTrue(all_complete(d))
        self.assertFalse(should_dispatch(d,{'all_complete':True},9999))
    def test_tracked_progress_requires_run_identity_and_keeps_original_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'worker-status.json').write_text(json.dumps({'run_id':'run','worker':0,'heartbeat_at':900}))
            (root/'controller-status.json').write_text(json.dumps({'optimizer_step':7,'optimizer_step_observed_at':100,'at':950}))
            with patch.object(watch,'DEEPSCALER_ROOT',root):
                row=watch.tracked_progress('qwen3-4b-base-deepscaler-sync-grpo-20260917','run')
                self.assertEqual(row['optimizer_step_observed_at'],100)
                self.assertEqual(row['worker_heartbeat_at'],900)
                self.assertIn('error',watch.tracked_progress('qwen3-4b-base-deepscaler-sync-grpo-20260917','other'))
    def test_error_change_wakes_manager(self):
        d=self.data(); last={'fingerprint':fingerprint(d),'dispatched_at':1000}
        self.assertTrue(should_dispatch({'error':'board unavailable'},last,1400))

if __name__=='__main__':unittest.main()
