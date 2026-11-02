"""Write plan.json for one SFT-start beta=0 run from the fp32 stop-turn plan (recipe source of truth).

usage: build_plan.py <run dir> <sft step> <unseen parquet> <unseen rows>
"""
import copy,hashlib,json,sys
from pathlib import Path
G=Path('/home/rebecca/grpo-gsm8k-20260912')
D=Path(sys.argv[1]);STEP=int(sys.argv[2]);PARQUET=Path(sys.argv[3]);ROWS=int(sys.argv[4])
RUNS={80:dict(tpu='rebecca-jobman-us-east5-v6e32-five-2026-rd9277da18589a5f8c395',accelerator='v6e-32',resource='us-east5-v6e32-five-20260914:4',zone='us-east5-b',
              revision='0176ec98ab635ed68c3b7aab97950955fcecbc0c'),
      160:dict(tpu='rebecca-jobman-east5-v5p32-extra-202609-rbfa2d1c1bf2988adadbc',accelerator='v5p-32',resource='east5-v5p32-extra-20260915:0',zone='us-east5-a',
               revision='72b412f36ac43db65278b7c3662fcf400f97fc72')}
r=RUNS[STEP];acc=r['accelerator']
src=json.loads((G/'stopturn4096-fp32-v5p64-20261001/plan.json').read_text())
plan=copy.deepcopy(src)
job=f'gemma4-sft{STEP}-rlvr-beta0-{acc.replace("-","")}-20261003-r1'
exp=f'gemma4-26b-a4b-gsm8k-sft{STEP}-rlvr-beta0-20261003'
out=f'gs://rebecca_east5/afterpretraining/grpo-gsm8k/{job}'
ckpt=f'gs://rebecca_east5/afterpretraining/grpo-gsm8k/sft-cot6144-inputs/{r["revision"]}/checkpoints/{STEP}/model_params'
N=ROWS//32
train_file=str(D/'data/train.parquet')
over={'run_name':job,'base_output_directory':out,'num_batches':str(N),'learning_rate_schedule_steps':str(N),'wandb_run_name':job,'load_parameters_path':ckpt}
cmd=[]
for a in src['command']:
    k=a.split('=',1)[0]
    if a.endswith('gemma_production_entry_20260919.py'):a=str(D/'gemma_production_entry_20260919.py')
    elif k in over:a=k+'='+over[k]
    cmd.append(a)
cmd.insert(cmd.index('rl.num_generations=8')+1,'rl.grpo_beta=0.0')
cmd.insert(cmd.index('rl.grpo_beta=0.0')+1,'hf_train_files='+train_file)
plan['command']=cmd
workers={'v5p-64':8,'v5p-32':4,'v6e-32':8}[acc]
plan['env'].update(TPU_ZONE=r['zone'],TPU_ACCELERATOR=acc,TPU_WORKER_COUNT=str(workers),JOB_ID=job,WANDB_RUN_ID=job,GRPO_TOTAL_STEPS=str(N),GRPO_TRAIN_FILE=train_file)
plan.update(job_id=job,experiment_id=exp,output_uri=out,resource_id=r['resource'],total_steps=N,fresh_start=True,shard_id=f'gsm8k-sft{STEP}-rlvr-beta0',
            controller_unit=f'gemma-grpo-sft{STEP}-rlvr-beta0.service',
            entry_sha256=hashlib.sha256((D/'gemma_production_entry_20260919.py').read_bytes()).hexdigest(),
            wandb_url=f'https://wandb.ai/yec01764/gsm8k-grpo-maxtext-tunix/runs/{job}')
plan['verification']=f'Prepared only: {workers} hosts, {workers*4} chips, layout {acc} in layouts.py, rollout EP{workers*2}/TP2, fp32 master weights + bf16 compute, batch32 x8 generations, beta 0. Runtime not verified.'
plan['capacity_policy']=dict(accelerator=acc,tpu_name=r['tpu'],zone=r['zone'],name_contains='rebecca',user_authorized=True,explicit_nodes=[],explicit_nodes_approved=False,
    note='User 2026-10-03 selected exactly this TPU for this run; launch when READY and all hosts idle. No other TPU, no provisioning, no preemption.')
plan['intermediate_cache']['root']=str(D/'intermediate-cache')
plan['durability'].update(cadence_change_20261001=None,cadence_verification='Awaiting measured optimizer speed',
    reason='Same cadence as the fp32 stop-turn setup (every 25 optimizer steps, keep 2) to rebecca_east5; no verified writable shared filesystem for this placement')
plan['durability'].pop('cadence_change_20261001')
plan['checkpoint_publication']=dict(enabled=False,reason='Same as the fp32 stop-turn setup: checkpoints stay in rebecca_east5. HF token on the controller is expired (2026-10-03), so HF publication is not possible until re-login.')
plan['data']=dict(dataset='openai/gsm8k',subset='main',split='train',selection=f'GSM8K train rows not consumed by SFT step {STEP} of gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916 (includes train rows absent from camel-ai/gsm8k_distilled)',
    rows=ROWS,used_rows=N*32,dropped_by_drop_remainder=ROWS-N*32,file=train_file,sha256=hashlib.sha256(PARQUET.read_bytes()).hexdigest(),
    order='MaxText grain shuffle(seed=42) of the parquet rows, then the first num_batches*32',evidence='/home/rebecca/grpo-gsm8k-20260912/sft-cot6144-rlvr-beta0-20261003/data/')
plan['init_checkpoint']=dict(repo='dureduck/gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916',tag=f'checkpoint-{STEP}',revision=r['revision'],step=STEP,
    region_local_copy=ckpt,staged_from='HF public revision, sha256-verified per file against publication-manifest.json, staged on an east5 TPU host (no cross-region copy)',
    receipt=ckpt.rsplit('/',1)[0]+'/stage-receipt.json',restore_verified=False)
plan['protocol_change']=dict(date='2026-10-03',from_experiment=src['experiment_id'],
    changes=[f'init: SFT step {STEP} model_params (native Tunix SFT checkpoint) instead of the base checkpoint; fresh optimizer',
             'grpo_beta 0.05 -> 0.0 (user 2026-10-03)',
             f'train data: only GSM8K train rows unseen by SFT step {STEP} (hf_train_files parquet; same openai/gsm8k processing, prompt template and reward)',
             f'num_batches / learning_rate_schedule_steps 233 -> {N} (one pass over the unseen rows; cosine schedule and warmup fraction unchanged)',
             f'placement: exactly {r["tpu"]} ({acc}, {r["zone"]})'+{'v5p-32':'; v5p-32 layout FSDP8xTP2, micro 8 / rollout EP8xTP2','v6e-32':'; v6e-32 layout of the bf16 stop-turn run: micro 1, FSDP8xCP2xTP2, 4 seqs, 1024x128-token KV blocks / rollout EP16xTP2'}[acc]+' (same effective batch 32x8, precision and recipe; memory fit unverified)',
             'HF checkpoint publication off (as in the source plan; HF token expired)'],
    unchanged='prompt template (gsm8k_rl_messages + SFT chat template), stop_token_ids [1,105,106], 4096 context, batch 32 x 8 generations, lr 5e-7 cosine, reward weights, fp32 master weights/bf16 compute, temperature 0.9/top-k 50/top-p 0.95, checkpoint every 25 keep 2',
    authorized_by='user 2026-10-03: RLVR on SFT steps 80 and 160 only, each on its own unseen remainder; grpo-gsm8k fp32 setup with KL beta = 0; TPUs '+', '.join(v['tpu'] for v in RUNS.values()))
for k in ('hbm_tuning','training_memory_fix','layouts','migration'):plan.pop(k,None)
(D/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(job,exp,N,ROWS)
