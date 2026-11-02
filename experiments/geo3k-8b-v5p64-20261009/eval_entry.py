"""Step-0 Geo3K held-out baseline for Qwen3-VL-8B; exits before any optimizer update.

Generation, prompts, greedy decoding, scoring and truncation accounting are the
parity evaluator's (qwen3vl/grpo/parity_eval.py). Only result delivery differs:
no shared filesystem, so each JAX process writes its own local JSONL and uploads
it create-once to the same-region bucket; the controller aggregates.
"""
from pathlib import Path
import copy,hashlib,json,os,sys,time
import jax
from qwen3vl.grpo import parity_eval

R=Path(os.environ['QWEN_PARITY_ROOT'])

def evaluate(config,rollout,rollout_config,processor,wandb,*,rollout_step,optimizer_step):
    from qwen3vl.grpo import data,runtime
    from qwen3vl.reward_fn import geo3k
    from mathruler.grader import extract_boxed_content
    protocol_bytes=(R/'protocol.json').read_bytes();protocol=json.loads(protocol_bytes)
    manifest=hashlib.sha256(protocol_bytes).hexdigest()
    assert rollout_step==0 and optimizer_step==0
    rank=jax.process_index();count=jax.process_count()
    dataset=data._load_hf_dataset(config.dataset_id,'test')
    assert len(dataset)==601 and count==8
    # Equal 76-example host batches, seven excluded padding rows in total (as parity).
    ids=[rank*76+i for i in range(76)]
    prepared=[data.PrepareGeo3K().map(dataset[i%601]) for i in ids]
    prompts=[data.apply_chat_template(processor,b['question'],config.system_prompt) for b in prepared]
    cfg=copy.copy(rollout_config);cfg.temperature=0.0;cfg.top_p=1.0;cfg.top_k=None;cfg.seed=0
    budget=protocol['evaluation']['max_new_tokens']
    print(f'BASELINE_EVAL_START rank={rank} prompts={len(prompts)} max_new_tokens={budget}',flush=True)
    started=time.time()
    out=parity_eval_generate(runtime,rollout,prompts,[b['image'] for b in prepared],cfg,config)
    elapsed=time.time()-started
    terminated=getattr(out,'terminated',None)
    records=[]
    for j,(idx,b,text,tokens,prompt) in enumerate(zip(ids,prepared,out.text,out.tokens,prompts,strict=True)):
        if idx>=601:continue
        answer=extract_boxed_content(text)
        records.append(dict(index=idx,prompt=prompt,output=text,answer=answer,ground_truth=b['label'][0],correct=geo3k.answer_reward(text,b['label'][0]),format=geo3k.format_reward(text),generated_tokens=len(tokens),truncated=(not bool(terminated[j]) if terminated is not None else len(tokens)>=budget),extraction_failed=(not answer or answer=='None'),manifest_sha256=manifest,optimizer_step=0,rollout_step=0,jax_rank=rank))
    body=''.join(json.dumps(r)+'\n' for r in records)
    local=R/'evaluation'/'update-000000'/f'rank-{rank}.jsonl';local.parent.mkdir(parents=True,exist_ok=True)
    tmp=local.with_suffix('.tmp');tmp.write_text(body);tmp.replace(local)
    receipt=dict(rank=rank,rows=len(records),generation_seconds=elapsed,local=str(local),uploaded=None)
    try:
        from google.cloud import storage
        from checkpoint_archive import checked_bucket
        bucket,_=checked_bucket(storage.Client(),protocol['recovery']['bucket'])
        blob=bucket.blob(protocol['experiment_id']+f'/evaluation/update-000000/rank-{rank}.jsonl')
        blob.upload_from_string(body,content_type='application/jsonl',if_generation_match=0)
        receipt['uploaded']='gs://'+bucket.name+'/'+blob.name
    except Exception as exc:
        receipt['upload_error']=repr(exc)[:500]
    (local.parent/f'rank-{rank}.receipt.json').write_text(json.dumps(receipt))
    print('BASELINE_EVAL_WRITTEN='+json.dumps(receipt),flush=True)
    runtime.host_barrier(config,'baseline_eval_written_0')
    print('BASELINE_EVAL_COMPLETE; stopping before training',flush=True)
    sys.exit(0)

def parity_eval_generate(runtime,rollout,prompts,images,cfg,config):
    # Same call, chunk count (19 x 4 prompts) and seed offset as parity_eval.evaluate.
    return runtime.generate_in_chunks(rollout,prompts,images,cfg,19,-1000,host_config=config)

parity_eval.evaluate=evaluate
from qwen3vl.grpo.runner import main
main()
raise SystemExit('runner returned without running the step-0 baseline evaluation')
