import sys,json,hashlib,time,fcntl,yaml
from pathlib import Path
sys.path.insert(0,'/home/rebecca/grpo-gsm8k-20260912')
import auto_gemma_east5_v6e32 as east
from test_gemma_v6e32_smoke import recipe
from gemma_v6e32_train_entry import validate_config
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board import default_registry_path,BoardRegistry
from jobman.board_assignments import request_lock
east.configure();a=east.launch;r=a.ROOT;d=r/'east5-v6e32-validation';t=json.loads((d/'target.json').read_text());a.validate_node(t['identity'],t['node']);a.verify_adapter(dict(identity=t['identity'],resource_id=a.EXACT_TARGET[0]))
row=dict(resource_id=a.EXACT_TARGET[0],tpu_name=a.EXACT_TARGET[1],accelerator='v6e-32',zone='us-east5-b',cloud_state='READY',job_id=None,reservation={'kind':'NONE','confirmed':True})
assert a.eligible(row)
for update in [dict(tpu_name='wrong'),dict(resource_id='wrong'),dict(zone='us-central1-b'),dict(job_id='other')]:assert not a.eligible(dict(row,**update))
cfg=recipe();cfg.update(load_parameters_path=a.CHECKPOINT.rsplit('/',1)[0]+'/items',base_output_directory=a.OUTPUT,run_name=a.JOB,wandb_run_name=a.JOB);validate_config(cfg,32,32,'us-east5')
for key in ['load_parameters_path','base_output_directory']:
 bad=dict(cfg);bad[key]='gs://rebecca_central1/wrong'
 try:validate_config(bad,32,32,'us-east5')
 except ValueError:pass
 else:raise AssertionError('Cross-region configuration accepted')
p=json.loads((r/'v6e32-smoke-validation/retry-protocol.json').read_text());p.update(job=a.JOB,resolved_recipe=cfg,topology='v6e-32; eight workers x four devices; us-east5-b',exact_target=a.EXACT_TARGET,checkpoint_metadata={'uri':a.CHECKPOINT,'region':'US-EAST5','commit_timestamp_nsecs':1789173537336919118,'scan_layers':False});p.pop('manifest_hash',None);p['manifest_hash']=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest();(d/'protocol.json').write_text(json.dumps(p,indent=2)+'\n')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
proof=json.loads((r/'v6e32-smoke-validation/auto-launch-manifest.json').read_text());proof.update(job_id=a.JOB,region=a.REGION,checkpoint_metadata=a.CHECKPOINT,exact_target=a.EXACT_TARGET)
proof['validated_sources']={p:sha(Path(p)) for p in proof['validated_sources']};proof['validated_sources'][str(r/'auto_gemma_east5_v6e32.py')]=sha(r/'auto_gemma_east5_v6e32.py');proof['files']=[dict(x,sha256=sha(Path(x['source']))) for x in proof['files']];proof['retry_protocol']={'path':str(d/'protocol.json'),'sha256':sha(d/'protocol.json')};proof['east5_validation']='14 launcher tests plus exact target, region, resolved configuration and observer checks passed';a.atomic_text(a.MANIFEST,json.dumps(proof,indent=2)+'\n');a.payload()
db=Database()
with (a.STATE_DIR/'controller.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 runs=ExternalRuns(db).rows(a.EXPERIMENT);assert len(runs)==2 and all(r['state']=='LOST' for r in runs)
 a.atomic_text(a.STATE_DIR/'r2-retired.json',json.dumps({'controller_state':a.read_state(),'external_runs':runs,'recorded_at':time.time()},indent=2)+'\n')
 with request_lock(db.root):
  path=default_registry_path(db);data=yaml.safe_load(path.read_text());entry=next(e for e in data['experiments'] if e['id']==a.EXPERIMENT)
  assert entry['allowed_regions'] in [['us-central1'],['us-central1','us-east5']]
  entry['allowed_regions']=['us-central1','us-east5'];entry['artifact_buckets']['us-east5']=['rebecca_east5'];BoardRegistry.model_validate(data);a.atomic_text(path,yaml.safe_dump(data,sort_keys=False))
 a.save({'retired_run_ids':[r['run_id'] for r in runs],'job_id':a.JOB},'WAITING_FOR_CAPACITY',reason='Authorized exact east5 target; corrected smoke pending')
 marker=a.STATE_DIR/'dispatched'
 if marker.exists():marker.rename(a.STATE_DIR/'dispatched.r2')
 drop=Path('/home/rebecca/.config/systemd/user/gemma-v6e32-smoke-auto.service.d');drop.mkdir(exist_ok=True)
 (drop/'east5.conf').write_text('[Unit]\nDescription=Launch authorized Gemma GRPO smoke on the exact east5 v6e-32\n\n[Service]\nExecStart=\nExecStart=/home/rebecca/.venvs/jobman-v4/bin/python /home/rebecca/grpo-gsm8k-20260912/auto_gemma_east5_v6e32.py\n')
print('Automatic east5 launch armed; protocol '+p['manifest_hash'])
