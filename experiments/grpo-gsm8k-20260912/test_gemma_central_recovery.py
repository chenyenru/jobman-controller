import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock,patch
import auto_gemma_central_v6e32_r6 as r

IDENTITY=dict(project='vision-mix',zone='us-central1-b',accelerator='v6e-32',queue_name=r.QUEUE,
              config_hash=r.CONFIG_HASH,generation=4,tpu_name='replacement')

class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        for key,value in [('STATE_DIR',self.root),('STATE',self.root/'status.json')]:
            p=patch.object(r.launch,key,value);p.start();self.addCleanup(p.stop)
        self.state=dict(phase='DISPATCHED',run_id='old',resource_id=r.RESOURCE,identity=IDENTITY,cloud_node_id='123',cloud_create_time='date',retired_run_ids=['earlier'])
        self.run=dict(run_id='old',claim_token='token',state='LOST')

    def test_scope_is_same_slot_configuration_and_generation(self):
        r.validate_scope(IDENTITY);r.validate_scope(dict(IDENTITY,generation=5,tpu_name='next-replacement'))
        for change in [{'zone':'us-east5-b'},{'config_hash':'different'},{'generation':3},{'accelerator':'v6e-8'},{'queue_name':'another'}]:
            with self.subTest(change=change),self.assertRaises(ValueError):r.validate_scope(dict(IDENTITY,**change))

    def test_only_exact_cloud_404_counts_as_absence(self):
        reader=MagicMock()
        for error in [ValueError('Cloud TPU identity lookup HTTP 403: permission denied'),TimeoutError('ssh failed'),ValueError('not found')]:
            reader.describe.side_effect=error
            with self.assertRaises(type(error)):r.source_absent(IDENTITY,reader)
        reader.describe.side_effect=ValueError('Cloud TPU identity lookup HTTP 404: exact resource not found')
        self.assertEqual(r.source_absent(IDENTITY,reader),(True,None))

    def recover(self,absent=True,node=None):
        with patch.object(r,'ExternalRuns') as store,patch.object(r,'source_absent',return_value=(absent,node)):
            store.return_value.rows.return_value=[self.run]
            store.return_value.observe.return_value=dict(self.run,state='UNKNOWN')
            result=r.recover(self.state,MagicMock(),MagicMock())
            return result,store

    def test_fenced_lost_plus_absence_preserves_evidence_and_rearms(self):
        result,_=self.recover()
        self.assertEqual(result,'recovered')
        current=r.launch.read_state()
        self.assertNotIn('run_id',current)
        self.assertEqual(current['retired_run_ids'],['earlier','old'])
        self.assertEqual(json.loads((self.root/'attempts/old/retired-state.json').read_text())['run_id'],'old')

    def test_absence_waits_for_normal_fencing(self):
        self.run['state']='RUNNING'
        result,store=self.recover()
        self.assertEqual(result,'wait');store.return_value.observe.assert_called_once()
        self.assertEqual(r.launch.read_state()['run_id'],'old')

    def test_observed_update_prevents_step_zero_restart(self):
        self.state['measured_optimizer_step']=1
        result,store=self.recover()
        self.assertEqual(result,'wait');store.return_value.observe.assert_not_called()
        self.assertEqual(r.launch.read_state()['phase'],'NEEDS_ATTENTION')

    def test_partial_evidence_preserves_update_and_failure_on_loss(self):
        dest=self.root/'attempts/old';dest.mkdir(parents=True)
        for value in ({'optimizer_step':1},{'state':'FAILED'}):
            with self.subTest(value=value):
                self.state['phase']='DISPATCHED'
                self.state.pop('measured_optimizer_step',None)
                (dest/'worker-0.status').write_text(json.dumps(value))
                result,store=self.recover()
                self.assertEqual(result,'wait')
                self.assertEqual(r.launch.read_state()['phase'],'NEEDS_ATTENTION')
                store.return_value.observe.assert_not_called()

    def test_live_dispatched_owner_is_monitored_not_relaunched(self):
        self.run['state']='RUNNING'
        with patch.object(r,'evidence',return_value=[{'state':'RUNNING'}]*8):
            result,_=self.recover(False,dict(id='123',createTime='date'))
        self.assertEqual(result,'wait');self.assertEqual(r.launch.read_state()['phase'],'DISPATCHED')

    def test_existing_predispatch_claim_resumes_setup(self):
        self.run['state']='RUNNING';self.state['phase']='STAGED'
        result,_=self.recover(False,dict(id='123',createTime='date'))
        self.assertEqual(result,'resume')

    def test_inactive_claim_on_extant_tpu_never_rearms(self):
        with self.assertRaisesRegex(ValueError,'inactive'):
            self.recover(False,dict(id='123',createTime='date'))

    def test_worker_failure_and_completion_stop_automatic_launch(self):
        self.assertEqual(r.decision({},[{'state':'FAILED'}])[0],'NEEDS_ATTENTION')
        self.assertEqual(r.decision({},[{'state':'SUCCEEDED'}]*8)[0],'REVIEW_REQUIRED')
        self.assertEqual(r.decision({},[{'state':'SUCCEEDED'}]*7)[0],'DISPATCHED')

    def test_observer_accepts_only_authorized_r6_slot(self):
        from board_activity_observer import adapter_request
        with patch.object(r.launch,'JOB',r.JOB):
            state=dict(self.state,resource_id=r.RESOURCE)
            run=dict(run_id='test',claim_token='test',experiment_id=r.launch.EXPERIMENT,resource_id=r.RESOURCE,
                     tpu_name=IDENTITY['tpu_name'],created_at=1,detail=r.launch.tracking(state,'PREPARING'))
            self.assertEqual(adapter_request(run,IDENTITY)['job_id'],r.JOB)
            for change in [{'queue_name':'wrong'},{'config_hash':'wrong'},{'generation':3}]:
                with self.assertRaises(ValueError):adapter_request(run,dict(IDENTITY,**change))

if __name__=='__main__':unittest.main()
