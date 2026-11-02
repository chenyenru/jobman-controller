"""Exercise the actual remote collector through assembly and the worker guard.

External commands are mocked; these tests never contact TPUs, GCS, or W&B.
"""
import contextlib, hashlib, io, json, subprocess, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch
from collect_prerequisites import REMOTE, ROOT
from prerequisite_evidence import assemble
from check_prerequisites import validate
from launch_once import EXPERIMENT, validate_binding
from dispatch_smoke import request

class CollectionIntegration(unittest.TestCase):
    def collect(self, mutation=None, restore=False, receipt_mutation=None):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); now=time.time()
            identity=dict(tpu_name='test-sft',zone='us-east5-b',project='vision-mix',accelerator='v6e-8')
            attempt=dict(experiment_id=EXPERIMENT,run_id='a'*32,resource_id='test:0',identity=identity,
                         cloud_node_id='123',cloud_create_time='2026-09-17T00:00:00Z',restore_step=0)
            boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            script=b'exact smoke fixture'
            (root/'smoke_v6e8.sh').write_bytes(script)
            manifest=json.dumps({'files':{'smoke_v6e8.sh':{'bytes':len(script),'sha256':hashlib.sha256(script).hexdigest()}}})
            config=dict(run_id=attempt['run_id'],restore_step=0,boot_id=boot,verified_at=now,
                        payload_manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
                        script_sha256=hashlib.sha256(script).hexdigest(),resolved_sha256='resolved')
            expected=dict(python='3.12.14',sharding_sha256='patch',distributions=[dict(name='google-tunix',version='1')])
            actual=dict(python='3.12.14',patch_sha256='patch',distributions={'google-tunix':'1'})
            bucket={'location':'US-EAST5'}; checkpoint={'generation':'123'}; auth={'ok':True}
            if mutation: mutation(config,actual,bucket,checkpoint,auth)
            for name,value in [('saved-attempt.json',attempt),('config-preflight.json',config),
                               ('runtime-installed-provenance.json',expected),('recipe.json',{'maxtext_revision':'revision'})]:
                (root/name).write_text(json.dumps(value))
            (root/'payload-manifest.json').write_text(manifest)
            query={'attempt':attempt}
            if restore:
                attempt['restore_step']=1;config['restore_step']=1
                (root/'saved-attempt.json').write_text(json.dumps(attempt));(root/'config-preflight.json').write_text(json.dumps(config))
                (root/'data').mkdir();(root/'data/manifest.json').write_text(json.dumps({'train_jsonl_sha256':'data'}))
                receipt=dict(run_id=attempt['run_id'],worker=0,tpu_name=identity['tpu_name'],optimizer_step=1,recipe_hash=hashlib.sha256((root/'recipe.json').read_bytes()).hexdigest(),data_hash='data',manifest_uri='verified-uri',manifest_sha256='verified-hash')
                query['restore_verification']={'verified_at':now,'receipt':dict(receipt,identity=identity)}
                if receipt_mutation:receipt_mutation(receipt)
                (root/'restore-receipt.json').write_text(json.dumps(receipt))
            calls=[]
            def output(command,**kwargs):
                calls.append(command)
                if command[0].endswith('/venv/bin/python'):return json.dumps(actual)
                if command[0]=='git':return 'revision\n'
                if command[1:4]==['storage','buckets','describe']:return json.dumps(bucket)
                if command[1:4]==['storage','objects','describe']:return json.dumps(checkpoint)
                raise AssertionError(command)
            def run(command,**kwargs):
                calls.append(command)
                return subprocess.CompletedProcess(command,0 if auth['ok'] else 1,'AUTHENTICATED\n' if auth['ok'] else '', '')
            stdout=io.StringIO()
            with patch('sys.stdin',io.StringIO(json.dumps(query))),contextlib.redirect_stdout(stdout),patch('subprocess.check_output',side_effect=output),patch('subprocess.run',side_effect=run):
                exec(compile(REMOTE.replace(str(ROOT),str(root)),'collector-remote','exec'),{})
            facts=json.loads(stdout.getvalue())
            base=dict(run_id=attempt['run_id'],cloud_node_id='123',identity=identity,boot_id=boot,verified_at=now)
            worker=dict(base,all_devices_idle=True,exclusive_claim=True)
            observer=dict(base,tracked_observer_registered=True)
            evidence=assemble(attempt,worker,facts['config'],facts['runtime'],facts['storage'],facts['auth'],observer,facts['manifest'],time.time())
            env=dict(TPU_NAME='test-sft',EXPECTED_TPU='test-sft',TPU_ZONE='us-east5-b',TPU_WORKER_COUNT='1',COT_EXPECTED_RESTORE_STEP=str(attempt['restore_step']))
            validate_binding(attempt,evidence,env);validate(root,evidence,'test-sft',time.time())
            self.assertEqual(evidence['verified_at'],now)
            self.assertFalse(any('cp' in c or 'ls' in c for c in calls))
            return evidence

    def test_collector_output_passes_actual_worker_guards(self):self.collect()
    def test_changed_runtime_rejected(self):
        with self.assertRaisesRegex(ValueError,'Runtime version'):
            self.collect(lambda c,r,b,k,a:r['distributions'].update({'google-tunix':'2'}))
    def test_wrong_region_rejected(self):
        with self.assertRaisesRegex(ValueError,'locality'):
            self.collect(lambda c,r,b,k,a:b.update(location='EUROPE-WEST4'))
    def test_missing_checkpoint_rejected(self):
        with self.assertRaisesRegex(ValueError,'metadata inaccessible'):
            self.collect(lambda c,r,b,k,a:k.clear())
    def test_auth_failure_rejected(self):
        with self.assertRaisesRegex(ValueError,'authentication failed'):
            self.collect(lambda c,r,b,k,a:a.update(ok=False))
    def test_expired_config_rejected(self):
        with self.assertRaisesRegex(ValueError,'expired'):
            self.collect(lambda c,r,b,k,a:c.update(verified_at=time.time()-121))
    def test_reboot_rejected(self):
        with self.assertRaisesRegex(ValueError,'boot differs'):
            self.collect(lambda c,r,b,k,a:c.update(boot_id='other-boot'))

    def test_restore_step_one_passes_worker_guards(self):self.collect(restore=True)
    def test_restore_changed_receipt_rejected(self):
        with self.assertRaisesRegex(ValueError,'restore receipt differs'):
            self.collect(restore=True,receipt_mutation=lambda r:r.update(manifest_sha256='different'))
    def test_restore_changed_step_rejected(self):
        with self.assertRaises(ValueError):
            self.collect(restore=True,receipt_mutation=lambda r:r.update(optimizer_step=2))

if __name__=='__main__':unittest.main()
