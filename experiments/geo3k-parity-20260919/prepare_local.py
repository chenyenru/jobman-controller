from pathlib import Path
import json,hashlib,subprocess,shutil,yaml,fcntl,os
from jobman.board import BoardRegistry
from jobman.database import Database
from jobman.external import ExternalRuns
R=Path('/home/rebecca/geo3k-parity-20260919'); E='qwen3vl-2b-geo3k-verl-parity-20260919'
protocol=dict(schema=1,experiment_id=E,claim='early-learning parity; no convergence claim',model=dict(id='Qwen/Qwen3-VL-2B-Instruct',revision='89644892e4d85e24eaac8bacfd4f463576704203'),dataset=dict(id='hiyouga/geometry3k',revision='fd21e533e1e50d0662a2bf7b223e60511bd5f8b7',train_rows=2101,test_rows=601),seed=0,rollout_batches=20,global_prompts=512,generations_per_prompt=5,optimizer_updates=80,prompts_per_update=128,precision='bfloat16',topology='v6e-32: 8 hosts x 4 chips',training=dict(lr=1e-6,weight_decay=0.01,grad_clip=1.0,advantage_epsilon=1e-6,advantage_std_ddof=1,clip_ratio=0.2,dual_clip=3.0,kl_coefficient=0.01,kl_estimator='exp(ref-current)-(ref-current)-1',loss_reduction='sequence-mean-token-mean',epochs_per_rollout=1,adam_betas=[0.9,0.999],adam_epsilon=1e-8),decoding=dict(temperature=1.0,top_p=1.0,top_k=None,max_new_tokens=2048,max_prompt_tokens=1024,stop_token_ids=[151643,151645]),evaluation=dict(split='test',selection='all 601 rows in original order',shots=0,batches=[0,5,10,15,20],temperature=0.0,max_new_tokens=2048,metric='boxed-answer accuracy with mathruler; format reported separately',seed=0),system_prompt='You are a helpful assistant.',instruction='Reason through the geometry problem inside <think>...</think> tags, then put the final answer inside \\boxed{}.',image=dict(preserve_aspect_ratio=True,max_pixels=262144),data_order='Python Random(0) epoch permutations; fixed 10240-index artifact; sequential 128-prompt optimizer minibatches',verl_commit=subprocess.check_output(['git','-C',str(R/'verl-reference'),'rev-parse','HEAD'],text=True).strip(),tpu_git_commit=subprocess.check_output(['git','-C',str(R/'source'),'rev-parse','HEAD'],text=True).strip(),recovery=dict(tier='same-region GCS archive after each rollout; local NFS is staging only',bucket='rebecca_east5',prefix=E,save_every_optimizer_updates=4,hf_upload_every_optimizer_updates=20,hf_repository='dureduck/'+E,public=True,target_max_lost_minutes=15,cadence_status='must measure first rollout+upload; target not yet verified',max_failures_without_progress=3),baseline_status='prepared; GPU execution not yet scheduled',extension='No automatic extension beyond 20 batches; compare baseline before choosing more work',replication='seed 0 initial; seeds 1 and 2 pending initial comparison')
import random
rng=random.Random(0);order=[]
while len(order)<10240:
 a=list(range(2101));rng.shuffle(a);order.extend(a)
order=order[:10240];(R/'train-order.json').write_text(json.dumps(order))
protocol['train_order_sha256']=hashlib.sha256((R/'train-order.json').read_bytes()).hexdigest()
(R/'protocol.json').write_text(json.dumps(protocol,indent=2,sort_keys=True)+'\n')
c=yaml.safe_load((R/'source/config/grpo/geo3k-2b-train.yaml').read_text())
c['model']['path']=str(R/'model');c['data'].update(id=str(R/'dataset'),train_epochs=5,shuffle_seed=None)
c['rollout'].update(prompts_per_process=64,batch_size=4,fsdp=False)
c['training'].update(max_steps=80,weight_decay=0.01,grad_clip=1.0,advantage_epsilon=1e-6,clip_ratio_c=3.0)
c['vision'].update(forced_length=4096,forced_windows=8,forced_hw=4096)
c['checkpoint'].update(directory=str(R/'shared/checkpoints'),every_n_steps=4,max_to_keep=2)
c['logging'].update(wandb_enabled=True,wandb_project='qwen3vl-verl-parity',wandb_entity='yec01764',wandb_run_id=E+'-tpu-seed0',wandb_run_name='qwen3vl-2b-geo3k-tpu-seed0-20batches',wandb_resume='allow',sample_dump_directory=str(R/'samples'))
c['runtime'].update(run_id=E,mesh_shape=[8,4]);(R/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
reg=Path('/home/rebecca/.local/state/jobman/control-board.yaml')
with open(str(reg)+'.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 raw=yaml.safe_load(reg.read_text());assert not any(e['id']==E for e in raw['experiments'])
 raw['experiments'].append(dict(id=E,title='Qwen3-VL 2B Geo3K short VERL parity: seed0, 20 batches',task_kind='training',portable_task=str(R/'protocol.json'),checkpoint_id=protocol['model']['id']+'@'+protocol['model']['revision'],compatible_accelerators=['v6e-32'],allowed_regions=['us-east5'],artifact_buckets={'us-east5':['rebecca_east5']},assigned_resource_ids=['us-east5-v6e32-five-20260914:4'],priority='high'))
 BoardRegistry.model_validate(raw)
 tmp=reg.with_suffix('.parity.tmp');tmp.write_text(yaml.safe_dump(raw,sort_keys=False));os.replace(tmp,reg)
db=Database();db.register_experiment_shards(E,['seed0-20batches']);db.set_experiment_lifecycle(E,'ACTIVE',note='User authorized short matched Geo3K comparison and execution on verified idle v6e-32. Fresh pretrained start for paired baseline; protocol '+str(R/'protocol.json'))
run=ExternalRuns(db).claim(E,'seed0-20batches','us-east5-v6e32-five-20260914:4',expected_tpu_name='rebecca-jobman-us-east5-v6e32-five-2026-r0f04703c57be77f1fb46')
p=R/'claim.json';p.write_text(json.dumps(run));p.chmod(0o600)
db.record_workload_heartbeat(E,job_id=None,phase='staging',completed_units=None,total_units=80,detail=json.dumps(dict(protocol=str(R/'protocol.json'),workers=8,log_pattern=str(R/'logs/worker-{worker}.log'),status_pattern=str(R/'status/worker-{worker}.json'))))
print('Registered fresh comparison experiment and claimed verified idle capacity')
