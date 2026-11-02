from pathlib import Path
import json,hashlib,subprocess,shutil,yaml,fcntl,os,time
from jobman.board import BoardRegistry
from jobman.database import Database
from jobman.external import ExternalRuns
R=Path('/home/rebecca/geo3k-8b-v5p64-20261009');E='qwen3vl-8b-geo3k-v5p64-20261009'
PARITY=Path('/home/rebecca/geo3k-parity-20260919');RID='rebecca-explicit-7d8a02f95418:0';TPU='zhuangl-v5p-64'
parity=json.loads((PARITY/'protocol.json').read_text())
sha=lambda p:hashlib.sha256((R/p).read_bytes()).hexdigest()
# Same fixed Random(0) order as the parity run, kept for a later training phase.
shutil.copyfile(PARITY/'train-order.json',R/'train-order.json')
assert sha('train-order.json')==parity['train_order_sha256']
protocol=dict(schema=1,experiment_id=E,
 phase='step-0 held-out baseline only; no optimizer updates; training not authorized yet',
 purpose='Decide whether the 2048-token generation budget is adequate for Qwen3-VL-8B before fixing the training protocol',
 comparison='TPU-only; reuses the Geo3K parity protocol at 8B; not paired with a VERL run',
 model=dict(id='Qwen/Qwen3-VL-8B-Instruct',revision='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b',size='8b'),
 dataset=parity['dataset'],seed=0,precision='bfloat16',
 topology='v5p-64: 8 hosts x 4 chips (zhuangl-v5p-64, us-central1-a, lent capacity re-granted 2026-10-09)',
 system_prompt=parity['system_prompt'],instruction=parity['instruction'],image=parity['image'],
 decoding=parity['decoding'],evaluation=dict(parity['evaluation'],batches=[0]),
 template_sha256='3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4',
 evaluator_sha256=sha('source/qwen3vl/reward_fn/geo3k.py'),
 tpu_git_commit=subprocess.check_output(['git','-C',str(R/'source'),'rev-parse','HEAD'],text=True).strip(),
 source_snapshot='copy of '+str(PARITY/'source')+' (parity working tree, incl. uncommitted Geo3K files)',
 train_order_sha256=parity['train_order_sha256'],
 planned_training=dict(parity_settings={k:parity[k] for k in ('rollout_batches','global_prompts','generations_per_prompt','optimizer_updates','prompts_per_update','training')},completion_micro_batch_size=1,mesh_shape=[8,4],generation_budget='decided from this baseline'),
 recovery=dict(bucket='rebecca_central1',region='us-central1',prefix=E,hf_repository='dureduck/'+E,public=True,note='Eval-only phase writes per-rank JSONL create-once to the same-region bucket; checkpoint cadence set when training is authorized'),
 wandb=dict(entity='yec01764',project='qwen3vl-8b-geo3k',run_id=E+'-baseline-step0',logged_from='controller VM after aggregation (workers run without W&B credentials)'),
 results_analysis='controller aggregates 8 rank files; reports correct/total, format, truncation, extraction failures, and a repetition-loop check on truncated outputs')
protocol['file_sha256']={p:sha(p) for p in ['eval_entry.py','worker.py','launch_worker.sh','prepare.sh','control.py','checkpoint_archive.py','source/qwen3vl/grpo/parity_eval.py','source/qwen3vl/grpo/runner.py','source/qwen3vl/grpo/data.py','source/qwen3vl/reward_fn/geo3k.py','source/qwen3vl/model.py']}
(R/'protocol.json').write_text(json.dumps(protocol,indent=2,sort_keys=True)+'\n')
(R/'protocol.sha256').write_text(sha('protocol.json')+'\n')
c=yaml.safe_load((PARITY/'config.yaml').read_text())
c['model'].update(path=str(R/'model'),size='8b');c['data'].update(id=str(R/'dataset'))
c['checkpoint']={'directory':str(R/'checkpoints'),'every_n_steps':4,'max_to_keep':2}
c['logging'].update(wandb_enabled=False,wandb_project='qwen3vl-8b-geo3k',wandb_run_id=E+'-baseline-step0',wandb_run_name=E+'-baseline-step0',sample_dump_directory=str(R/'samples'))
c['runtime'].update(run_id=E,mesh_shape=[8,4])
assert c['training']['completion_micro_batch_size']==1 and c['rollout']['batch_size']==4 and c['rollout']['max_new_tokens']==2048
(R/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
reg=Path('/home/rebecca/.local/state/jobman/control-board.yaml')
with open(str(reg)+'.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 raw=yaml.safe_load(reg.read_text());assert not any(e['id']==E for e in raw['experiments'])
 shutil.copyfile(reg,R/'control-board.before-register.yaml')
 raw['experiments'].append(dict(id=E,title='Qwen3-VL 8B Geo3K: step-0 held-out baseline (2048-token budget check), v5p-64',task_kind='inference',portable_task=str(R/'protocol.json'),checkpoint_id=protocol['model']['id']+'@'+protocol['model']['revision'],compatible_accelerators=['v5p-64'],allowed_regions=['us-central1'],artifact_buckets={'us-central1':['rebecca_central1']},assigned_resource_ids=[RID],priority='high'))
 BoardRegistry.model_validate(raw)
 tmp=reg.with_suffix('.qwen8b.tmp');tmp.write_text(yaml.safe_dump(raw,sort_keys=False));os.replace(tmp,reg)
db=Database()
db.update_resource(RID,'READY',error=None)
db.register_experiment_shards(E,['baseline-eval-step0'])
db.set_experiment_lifecycle(E,'ACTIVE',note='User (2026-10-09): zhuangl-v5p-64 re-granted; prepare 8B Geo3K and run the step-0 601-question baseline at 2048 tokens, then stop before training. Protocol '+str(R/'protocol.json'))
run=ExternalRuns(db).claim(E,'baseline-eval-step0',RID,expected_tpu_name=TPU)
p=R/'claim.json';p.write_text(json.dumps(run));p.chmod(0o600)
db.record_workload_heartbeat(E,job_id=None,phase='staging',completed_units=0,total_units=601,detail=json.dumps(dict(protocol=str(R/'protocol.json'),workers=8,log_pattern=str(R/'logs/worker-{worker}.log'),status_pattern=str(R/'status/worker-{worker}.json'))))
print('Registered',E,'claimed',RID,'run',run['run_id'])
