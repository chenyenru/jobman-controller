"""Second step of reproducing this directory: run after clone_v2_experiment.py (which builds 5 x 64).

Applies the user's 8-answers-per-question decision (2026-10-10) with 48 prompts per host: 384 prompts
per rollout, 96 per optimizer update (12 per host), 6 rollout chunks of 64 answers per host, 60 rollout
batches = 23,040 order positions (15.04 passes over the 1,532 kept questions); generalizes the host
mapping in train_entry.py; reports the filtered selection in the sampling manifest; replaces the
copied DS identifiers in the protocol; recomputes hashes. These are exactly the edits applied by hand.
"""
import hashlib,json,random
from pathlib import Path
import yaml
R=Path(__file__).resolve().parent

def rep(path,pairs):
    p=R/path;s=p.read_text()
    for a,b in pairs:
        assert s.count(a)==1,(path,a[:60]);s=s.replace(a,b)
    p.write_text(s)

rep('train_entry.py',[
 ("BATCHES=P['training']['rollout_batches'];assert len(order)==BATCHES*512\n",
  "BATCHES=P['training']['rollout_batches']\n"
  "# v2: 48 prompts per host (8 generations each); an optimizer update takes 12 prompts per host (96 global).\n"
  "HOSTS=8;LOCAL=P['training']['prompts_per_host'];UPDATE_LOCAL=P['training']['prompts_per_update']//HOSTS\n"
  "GLOBAL=LOCAL*HOSTS;POOL=P['data_filter']['kept']\n"
  "assert LOCAL%UPDATE_LOCAL==0 and len(order)==BATCHES*GLOBAL\n"),
 ("    assert jax.process_count()==8 and config.num_prompts==64 and config.train_micro_batch_size==128\n",
  "    assert jax.process_count()==HOSTS and config.num_prompts==LOCAL and config.train_micro_batch_size==UPDATE_LOCAL*HOSTS\n"
  "    assert config.num_generations==P['training']['generations_per_prompt']\n"),
 ("        for local in range(64):\n            position=batch*512+(local//16)*128+host*16+local%16\n            idx=order[position]\n"
  "            row=dict(ds[idx]);row.update(source_index=idx,epoch=position//2101,sample_weight=1.0)",
  "        for local in range(LOCAL):\n            # Each optimizer update's 96 prompts are a contiguous slice of the order (12 per host).\n"
  "            position=batch*GLOBAL+(local//UPDATE_LOCAL)*(UPDATE_LOCAL*HOSTS)+host*UPDATE_LOCAL+local%UPDATE_LOCAL\n"
  "            idx=order[position]\n"
  "            row=dict(ds[idx]);row.update(source_index=idx,epoch=position//POOL,sample_weight=1.0)"),
 ("prompt_dataset_target_train_epochs=len(order)/2101","prompt_dataset_target_train_epochs=len(order)/POOL"),
 ("train_order_sha256=P['train_order']['sha256'])\n    return result",
  "train_order_sha256=P['train_order']['sha256'],\n        prompt_dataset_selection=P['data_filter']['rule'],prompt_dataset_selected_rows=POOL,"
  "prompt_dataset_excluded_file=P['data_filter']['file'],prompt_dataset_excluded_sha256=P['data_filter']['sha256'])\n    return result"),
 ('training_prompts=rollout_step*512','training_prompts=rollout_step*GLOBAL'),
])
c=yaml.safe_load((R/'config-train.yaml').read_text())
c['rollout'].update(prompts_per_process=48,generations_per_prompt=8)
c['training']['prompt_micro_batch_size']=96;c['data']['train_epochs']=16
c['training']['kl_coefficient']=0.0  # user 2026-10-10: no KL penalty, as in DAPO (no reference model loaded)
c['training']['master_weights_dtype']='float32'  # user 2026-10-10: fp32 master weights (bf16 updates of ~3e-6 rounded away)
(R/'config-train.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
kept=sorted(set(json.loads((R/'train-order-v2-240.json').read_text())));assert len(kept)==1532
rng=random.Random(0);order=[]
while len(order)<60*384:
    q=list(kept);rng.shuffle(q);order+=q
order=order[:60*384];(R/'train-order-v2-240.json').write_text(json.dumps(order))
rep('test_preflight.py',[("and c['training']['loss_aggregation']=='token-mean'",
  "and c['training']['loss_aggregation']=='token-mean' and c['rollout']['prompts_per_process']==48 "
  "and c['rollout']['generations_per_prompt']==8 and c['training']['prompt_micro_batch_size']==96 and c['training']['kl_coefficient']==0.0 and c['training']['master_weights_dtype']=='float32'")])
P=json.loads((R/'protocol-train.json').read_text())
P['training'].update(generations_per_prompt=8,prompts_per_host=48,global_prompts=384,prompts_per_update=96,train_epochs_cap=16,
    passes_over_train=round(len(order)/1532,2),answers_per_host_per_rollout=384,rollout_chunks_per_host=6)
P['train_order'].update(length=len(order),sha256=hashlib.sha256((R/'train-order-v2-240.json').read_bytes()).hexdigest())
P['train_order_sha256']=P['train_order']['sha256']
P['decision_record']['v2']['generations']=dict(at='2026-10-10',by='user',value='8 answers per question',
    agent_choice='48 prompts per host (384 answers per host per rollout, 96 prompts per optimizer update) so 240 steps fit before Sunday night; 64 per host would take ~6.4 min/step')
P['decision_record']['v2']['agent_choices']=P['decision_record']['v2']['agent_choices'].replace('5 generations x 64 prompts/host','8 generations x 48 prompts/host')
P['training']['training']['kl_coefficient']=0.0
P['training']['training']['master_weights_dtype']='float32'
P['precision']=dict(actor_parameters='float32 master weights; forward/backward on a bf16 cast (training.compute_view)',optimizer_state='float32 (AdamW moments follow the parameters)',rollout='bfloat16 (cast before sync, runtime.rollout_param_view)',evaluation='bfloat16 rollout model',reason='bf16 parameters absorbed only ~2-4% of 1e-6..3e-6 Adam updates (measured on Qwen3-VL-8B weights)')
P['decision_record']['v2']['precision']=dict(at='2026-10-10',by='user',value='implement fp32 master weights and restart v2 from step 0',evidence='real weights: share changed by one full-size Adam step in bf16: 1.7% at 1e-6, 3.3% at 3e-6; LayerNorm weights never; tiny-model test: fp32 master 100% vs bf16 2-4%')
P['decision_record']['v2']['kl']=dict(at='2026-10-10',by='user',value='kl_coefficient 0 (follow DAPO); reference model not loaded; KL-to-reference no longer logged')
P['decision_record']['v2']['agent_choices']=P['decision_record']['v2']['agent_choices'].replace(', KL 0.01 kept','')
P['purpose']=P['purpose'].replace('always-right questions removed)','always-right questions removed, 8 answers per question)')
keep={('comparison',),('source_snapshot',),('decision_record',),('parent_manifest_sha256',),('diagnostics',)}
def walk(o,path=()):
    if any(path[:len(k)]==k for k in keep):return o
    if isinstance(o,dict):return {k:walk(v,path+(k,)) for k,v in o.items()}
    if isinstance(o,list):return [walk(v,path+(str(i),)) for i,v in enumerate(o)]
    if isinstance(o,str):return o.replace('geo3k-8b-ds-v5p64-20261010','geo3k-8b-v2-v5p64-20261010').replace('qwen3vl-8b-geo3k-ds-v5p64-20261010','qwen3vl-8b-geo3k-v2-v5p64-20261010')
    return o
P=walk(P)
P['config_sha256']=hashlib.sha256((R/'config-train.yaml').read_bytes()).hexdigest()
for f in list(P['file_sha256']):P['file_sha256'][f]=hashlib.sha256((R/f).read_bytes()).hexdigest()
(R/'protocol-train.json').write_text(json.dumps(P,indent=1,sort_keys=True))
(R/'protocol-train.sha256').write_text(hashlib.sha256((R/'protocol-train.json').read_bytes()).hexdigest()+'\n')
