import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock,patch
import auto_gemma_v6e32_smoke as auto

IDENTITY=dict(project='vision-mix',zone='us-central1-b',accelerator='v6e-32',
              tpu_name='test-tpu',queue_name='test-queue',generation=2,config_hash='hash')
NODE=dict(name='projects/vision-mix/locations/us-central1-b/nodes/test-tpu',
          id='12345',createTime='2026-09-16T00:00:00Z',acceleratorType='v6e-32',
          state='READY',health='HEALTHY',networkEndpoints=[{'accessConfig':{'externalIp':'192.0.2.1'}}]*8)
ROW=dict(resource_id='queue:0',accelerator='v6e-32',zone='us-central1-b',cloud_state='READY',
         reservation={'kind':'NONE','confirmed':True},job_id=None)


class AutoSmokeTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        for name,value in [('STATE_DIR',self.root),('STATE',self.root/'status.json')]:
            p=patch.object(auto,name,value);p.start();self.addCleanup(p.stop)

    def state(self,**kwargs):
        value=dict(phase='CLAIMED',run_id='run1',resource_id='queue:0',identity=IDENTITY,
                   cloud_node_id='12345',cloud_create_time=NODE['createTime'])
        value.update(kwargs);auto.STATE.write_text(json.dumps(value));return value

    def test_eligibility_rejects_other_work_and_regions(self):
        self.assertTrue(auto.eligible(ROW))
        self.assertTrue(auto.eligible(dict(ROW,reservation=dict(kind='ASSIGNMENT',experiment_id=auto.EXPERIMENT,confirmed=True))))
        for update in [dict(job_id='training'),dict(zone='us-east5-b'),dict(zone='us-central2-b'),
                       dict(cloud_state='PREEMPTED'),dict(accelerator='v6e-8'),
                       dict(reservation={'kind':'ASSIGNMENT','confirmed':True}),
                       dict(reservation={'kind':'NONE','confirmed':False})]:
            self.assertFalse(auto.eligible(dict(ROW,**update)))

    def test_node_readiness_and_topology_fail_closed(self):
        auto.validate_node(IDENTITY,NODE)
        for change in [dict(health='UNHEALTHY_MAINTENANCE'),dict(state='PREEMPTED'),
                       dict(networkEndpoints=NODE['networkEndpoints'][:4]),dict(name='wrong-tpu')]:
            with self.assertRaises(RuntimeError):auto.validate_node(IDENTITY,dict(NODE,**change))

    def test_direct_idle_transport_preserves_command_and_rejects_replacement(self):
        run=auto.idle_runner(IDENTITY,NODE,['trusted-alias']*8)
        args=['gcloud','compute','tpus','tpu-vm','ssh','rebecca@test-tpu',
              '--project=vision-mix','--zone=us-central1-b','--worker=3',
              '--command=sudo -n python3 -c EXACT_PROBE']
        with patch.object(auto.subprocess,'run') as ssh:
            run(args,timeout=45,check=False,text=True,capture_output=True)
            actual=ssh.call_args.args[0]
            self.assertEqual(actual[-1],'sudo -n python3 -c EXACT_PROBE')
            self.assertIn('HostKeyAlias=trusted-alias',actual)
            self.assertIn('StrictHostKeyChecking=yes',actual)
            self.assertEqual(ssh.call_args.kwargs['timeout'],45)
        describe=['gcloud','compute','tpus','tpu-vm','describe','test-tpu',
                  '--project=vision-mix','--zone=us-central1-b']
        with patch.object(auto,'describe',return_value=dict(NODE,id='replacement')):
            with self.assertRaisesRegex(ValueError,'changed'):run(describe)
        with self.assertRaisesRegex(ValueError,'identity'):
            run([a.replace('vision-mix','another-project') for a in args])

    def test_waiting_never_calls_cloud_or_claims(self):
        with patch.object(auto,'Database'),patch.object(auto,'payload',return_value={}),\
             patch.object(auto,'snapshot',return_value={'resources':[]}),\
             patch.object(auto,'ExternalRuns') as store,patch.object(auto,'describe') as cloud,\
             patch.object(auto,'claim') as claim:
            store.return_value.rows.return_value=[];auto.run_once()
            cloud.assert_not_called();claim.assert_not_called()
        self.assertEqual(auto.read_state()['phase'],'WAITING_FOR_CAPACITY')

    def test_existing_attempt_without_receipt_never_duplicates(self):
        with patch.object(auto,'Database'),patch.object(auto,'payload',return_value={}),\
             patch.object(auto,'ExternalRuns') as store,patch.object(auto,'snapshot') as snapshot:
            store.return_value.rows.return_value=[{'run_id':'existing'}];auto.run_once()
            snapshot.assert_not_called()
        self.assertEqual(auto.read_state()['phase'],'NEEDS_ATTENTION')

    def test_only_explicitly_retired_lost_attempt_can_retry(self):
        for old_state,listed,expected in [('LOST',True,'WAITING_FOR_CAPACITY'),('RUNNING',True,'NEEDS_ATTENTION'),('LOST',False,'NEEDS_ATTENTION'),('SUCCEEDED',True,'NEEDS_ATTENTION')]:
            auto.STATE.write_text(json.dumps({'retired_run_ids':['old'] if listed else []}))
            with patch.object(auto,'Database'),patch.object(auto,'payload',return_value={}),\
                 patch.object(auto,'snapshot',return_value={'resources':[]}),\
                 patch.object(auto,'ExternalRuns') as store,patch.object(auto,'claim') as claim:
                store.return_value.rows.return_value=[{'run_id':'old','state':old_state}]
                auto.run_once();claim.assert_not_called()
            self.assertEqual(auto.read_state()['phase'],expected)

    def test_interrupted_dispatch_is_never_repeated(self):
        self.state(phase='DISPATCHING')
        with patch.object(auto,'Database') as db:
            auto.run_once();db.assert_not_called()
        self.assertEqual(auto.read_state()['phase'],'NEEDS_ATTENTION')

    def test_changed_source_disarms_launch(self):
        with patch.object(auto,'Database'),patch.object(auto,'payload',side_effect=RuntimeError('Validated source changed: file')):
            auto.main()
        self.assertEqual(auto.read_state()['phase'],'NEEDS_ATTENTION')

    def execute_claimed(self,remote,stage=None,node=NODE):
        with patch.object(auto,'Database'),patch.object(auto,'payload',return_value={'files':[]}),\
             patch.object(auto,'owned',return_value={'claim_token':'test-token'}),\
             patch.object(auto,'describe',return_value=node),patch.object(auto,'trust',return_value=['alias']*8),\
             patch.object(auto,'configure'),patch.object(auto,'stage_worker',side_effect=stage) as staging,\
             patch.object(auto.multi,'verify_central_idle',return_value={'observed_at':time.time()}),\
             patch.object(auto,'ExternalRuns'),patch.object(auto,'remote',side_effect=remote),\
             patch.object(auto.time,'sleep'):
            auto.main()
            return staging.call_count

    def test_staging_failure_preserves_claim_and_does_not_dispatch(self):
        self.state();calls=[]
        def fail(*args):raise RuntimeError('SCP timed out')
        self.execute_claimed(lambda *args:calls.append(args),stage=fail)
        state=auto.read_state();self.assertEqual(state['run_id'],'run1')
        self.assertEqual(state['phase'],'CLAIMED');self.assertFalse(state.get('staged'));self.assertEqual(calls,[])

    def test_physical_replacement_fences_claim(self):
        self.state();calls=[]
        self.execute_claimed(lambda *args:calls.append(args),node=dict(NODE,id='999'))
        self.assertEqual(auto.read_state()['phase'],'NEEDS_ATTENTION');self.assertEqual(calls,[])

    def test_partial_dispatch_failure_never_retries(self):
        state=self.state(staged=True);self.state(staged=True,staging_receipt=auto.staging_receipt(state,{"files":[]}));calls=[]
        def fail(node,aliases,worker,script):
            calls.append(worker)
            if worker==3:raise RuntimeError('SSH result ambiguous')
            return ''
        self.assertEqual(self.execute_claimed(fail),0)
        self.assertEqual(auto.read_state()['phase'],'NEEDS_ATTENTION')
        count=len(calls)
        self.execute_claimed(fail)
        self.assertEqual(len(calls),count)

    def test_success_dispatches_exactly_once_and_skips_completed_staging(self):
        state=self.state(staged=True);self.state(staged=True,staging_receipt=auto.staging_receipt(state,{"files":[]}));starts=[]
        def remote(node,aliases,worker,script):
            if script.startswith('set -eu'):
                self.assertEqual(auto.read_state()['phase'],'DISPATCHING')
                self.assertIn('GRPO_SMOKE_ONLY=1',script);self.assertIn('GEMMA_GRPO_HOST_OPTIMIZER=0',script)
                subprocess.run(['bash','-n'],input=script,text=True,check=True)
                starts.append(worker);return ''
            return json.dumps(dict(run_id='run1',job_id=auto.JOB,worker=worker,state='RUNNING'))
        self.assertEqual(self.execute_claimed(remote),0)
        self.assertEqual(sorted(starts),list(range(8)))
        self.assertEqual(auto.read_state()['phase'],'DISPATCHED')
        self.assertTrue((self.root/'dispatched').exists())
        self.execute_claimed(remote);self.assertEqual(len(starts),8)

    def test_retired_attempt_reuses_registry_without_duplicate_experiment(self):
        import contextlib
        import yaml
        db=MagicMock();db.root=self.root;db.resource_observation_identity.return_value=IDENTITY
        registry=self.root/'registry.yaml'
        entry=dict(id=auto.EXPERIMENT,title='smoke',task_kind='training',allowed_regions=['us-central1'],compatible_accelerators=['v6e-32'],assigned_resource_ids=['old:0'])
        registry.write_text(yaml.safe_dump({'version':1,'experiments':[entry]}))
        state=dict(resource_id='queue:0',identity=IDENTITY,retired_run_ids=['old'])
        with patch.object(auto,'request_lock',return_value=contextlib.nullcontext()),\
             patch.object(auto,'snapshot',return_value={'resources':[ROW]}),\
             patch.object(auto,'default_registry_path',return_value=registry),\
             patch.object(auto,'ExternalRuns') as store:
            store.return_value.rows.return_value=[dict(run_id='old',state='LOST',resource_id='old:0')]
            store.return_value.claim.return_value=dict(run_id='new',claim_token='new')
            auto.claim(db,state,{'observed_at':time.time()})
            store.return_value.claim.assert_called_once()
        entries=yaml.safe_load(registry.read_text())['experiments']
        self.assertEqual(len(entries),1);self.assertEqual(entries[0]['assigned_resource_ids'],['queue:0'])
        self.assertEqual(state['run_id'],'new')

    def test_observer_contract_matches_and_rejects_wrong_placement(self):
        sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
        from board_activity_observer import adapter_request
        state=self.state();auto.verify_adapter(state)
        run=dict(run_id='run1',claim_token='token',experiment_id=auto.EXPERIMENT,
                 resource_id='queue:0',tpu_name='test-tpu',created_at=1,detail=auto.tracking(state,'STAGING'))
        result=adapter_request(run,IDENTITY);self.assertEqual(result['total_steps'],1)
        for change in [dict(tpu_name='other'),dict(zone='us-east5-b'),dict(accelerator='v6e-8')]:
            with self.assertRaises(ValueError):adapter_request(run,dict(IDENTITY,**change))


if __name__=='__main__':unittest.main()
