import wandb,pandas as pd,numpy as np,json,datetime,math,os
os.environ['WANDB_SILENT']='true'
now=datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')
def rows(h):
    out={}
    for _,r in h.iterrows():
        d={k:(v.item() if hasattr(v,'item') else v) for k,v in r.items() if not k.startswith('_') and k not in('at','lineage/provenance','phase','phase_age_seconds') and not (isinstance(v,float) and math.isnan(v)) and not str(v).startswith('{')}
        out.setdefault(int(r['optimizer_step']) if 'optimizer_step' in r and not pd.isna(r.get('optimizer_step')) else int(r['_step']),{}).update(d)
    return out
U='https://wandb.ai/yec01764/ngu-base-replication/runs/'
# DeepScaleR
src=[('2g57pag5',2,34,'clean-qwen3-4b-base-deepscaler-sync-grpo-20260917 (steps 2-34; verified equal to its source runs)'),
     ('qwen3-deepscaler-v6e-32-60ec3b8b',35,40,'qwen3-4b-deepscaler-multihost-v6e-32 (60ec3b8b), resumed from 51ce9476/step-35'),
     ('qwen3-deepscaler-v6e-32-89e2ec31',41,60,'qwen3-4b-deepscaler-multihost-v6e-32 (89e2ec31), resumed from 60ec3b8b/step-40'),
     ('qwen3-deepscaler-v6e-32-a9992af4',61,62,'qwen3-4b-deepscaler-multihost-v6e-32 (a9992af4), resumed from 89e2ec31/step-60')]
ds={}
for rid,a,b,_ in src:
    r=rows(pd.read_csv(f'wbruns/{rid}.csv'))
    for s in range(a,b+1): ds[s]=r[s]
assert sorted(ds)==list(range(2,63))
cfg=dict(experiment_id='qwen3-4b-base-deepscaler-sync-grpo-20260917',generated_at=now,
 lineage_rule='Only the checkpoint lineage the run continues from: 2-34 as in the earlier clean run; 35-40 from 60ec3b8b; 41-60 from 89e2ec31; 61-62 from a9992af4. Boundary steps 40 and 60 are identical in both adjacent runs. Step 63 is excluded (not committed; latest durable checkpoint is 62).',
 source_urls=[U+x[0] for x in src],source_steps={x[3]:f'{x[1]}-{x[2]}' for x in src},
 excluded_branches='36-59 on branches resumed from step 35 other than 60ec3b8b; 41-47 on branches resumed from other step-40 checkpoints (ee0f3379, b1bb303b); 61-69 on 89e2ec31 and 60-61 on 5231f9ad/14dcf2e7',
 supersedes=U+'2g57pag5',step_semantics='step k = the optimizer update that produced checkpoint k')
run=wandb.init(entity='yec01764',project='ngu-base-replication',name='clean-qwen3-4b-base-deepscaler-sync-grpo-20260917-step62',tags=['clean-lineage'],config=cfg,job_type='clean-lineage')
for s in sorted(ds): run.log(ds[s],step=s)
print('DS',run.url); run.finish()
# Gemma
GU='https://wandb.ai/yec01764/gsm8k-grpo-maxtext-tunix/runs/gemma4-grpo-stopturn4096-v5p64-20260922-r1'
h=pd.read_csv('gemma_stopturn_history.csv')
gm={int(r['_step']):{k:(v.item() if hasattr(v,'item') else v) for k,v in r.items() if not k.startswith('_') and not (isinstance(v,float) and math.isnan(v))} for _,r in h.iterrows()}
missing=sorted(set(range(0,max(gm)+1))-set(gm))
cfg=dict(experiment_id='gemma4-26b-a4b-gsm8k-grpo-stopturn4096-20260922',generated_at=now,source_urls=[GU],
 source_steps={'gemma4-grpo-stopturn4096-v5p64-20260922-r1':f'0-{max(gm)} ({len(gm)})'},
 lineage_rule='Single W&B run resumed in place across placements, with a checkpoint every optimizer step. Values as logged. Each interruption left one step unlogged; older checkpoints are pruned, so the step logged just before an interruption cannot be cross-checked against checkpoint commit times.',
 missing_steps=missing,step_semantics='W&B trainer step as logged (0-indexed)',note='Fresh restart 2026-09-22 with end-of-turn stopping and 4096 context; W&B currently ends at step 34 while checkpoints have reached 36+.')
run=wandb.init(entity='yec01764',project='gsm8k-grpo-maxtext-tunix',name='clean-gemma4-grpo-stopturn4096-20260922',tags=['clean-lineage'],config=cfg,job_type='clean-lineage')
for s in sorted(gm): run.log(gm[s],step=s)
print('GEMMA',run.url,'missing',missing); run.finish()
