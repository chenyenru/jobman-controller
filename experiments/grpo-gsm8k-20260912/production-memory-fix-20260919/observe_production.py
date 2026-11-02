import sys,json,shlex
from pathlib import Path
R=Path('/home/rebecca/grpo-gsm8k-20260912');P=Path(__file__).parent
sys.path.insert(0,str(R));import launch_europe_v6e8_guarded as x
sys.path.insert(0,str(R/'europe-fit-20260918'));import fast_stage
plan=json.loads((P/'plan.json').read_text());x.RESOURCE=plan['resource_id'];x.TPU=x.Database().resource_observation_identity(x.RESOURCE)['tpu_name'];fast_stage.install(x)
code='''import pathlib,json,time
r=pathlib.Path(ROOT);job=JOB;p=r/(job+'.worker-0.status.json');a=r/(job+'.worker-0.audit');log=r/(job+'.worker-0.log')
o=dict(at=time.time(),status=json.loads(p.read_text()) if p.exists() else None,tail=log.read_text()[-6500:] if log.exists() else None)
for n in ['resolved-trainer.json','production-progress.json']:
 p=a/n
 if p.exists():
  v=json.loads(p.read_text());o[n]=({k:v.get(k) for k in ['num_batches','learning_rate_schedule_steps','batch_size','checkpoint_period','save_checkpoint_on_completion','load_parameters_path','base_output_directory']} if n.startswith('resolved') else v)
p=a/'completions.jsonl'
if p.exists():o['rollout_completions']=sum(1 for l in p.open())
print(json.dumps(o))
'''.replace('ROOT',repr(str(R))).replace('JOB',repr(plan['job_id']))
r=json.loads(x.ssh('python3 -c '+shlex.quote(code),timeout=60));(P/'current.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
