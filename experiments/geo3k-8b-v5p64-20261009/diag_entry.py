"""Exploratory 4096-token diagnostic on the 207 step-0 answers truncated at 2048; exits before training.

Same prompts, greedy decoding, scoring and truncation accounting as eval_entry.py;
only the selection (protocol-diag4096.json) and the generation budget differ.
"""
from pathlib import Path
import copy,hashlib,json,os,sys,time
import jax
from qwen3vl.grpo import parity_eval

R=Path(os.environ['QWEN_PARITY_ROOT']);M=R/'protocol-diag4096.json'
PER_RANK=28;CHUNKS=7  # 8 x 28 = 224 slots for 207 rows; 17 padding repeats are dropped

def evaluate(config,rollout,rollout_config,processor,wandb,*,rollout_step,optimizer_step):
    from qwen3vl.grpo import data,runtime
    from qwen3vl.reward_fn import geo3k
    from mathruler.grader import extract_boxed_content
    protocol_bytes=M.read_bytes();protocol=json.loads(protocol_bytes)
    manifest=hashlib.sha256(protocol_bytes).hexdigest()
    budget=protocol['evaluation']['max_new_tokens']
    assert rollout_step==0 and optimizer_step==0 and config.max_new_tokens==budget==4096
    sel=protocol['selection']['indices'];assert len(sel)==207
    rank=jax.process_index();assert jax.process_count()==8
    dataset=data._load_hf_dataset(config.dataset_id,'test');assert len(dataset)==601
    slots=[rank*PER_RANK+j for j in range(PER_RANK)]
    ids=[sel[p] if p<len(sel) else None for p in slots]
    prepared=[data.PrepareGeo3K().map(dataset[i if i is not None else sel[0]]) for i in ids]
    prompts=[data.apply_chat_template(processor,b['question'],config.system_prompt) for b in prepared]
    cfg=copy.copy(rollout_config);cfg.temperature=0.0;cfg.top_p=1.0;cfg.top_k=None;cfg.seed=0
    print(f'DIAG_EVAL_START rank={rank} prompts={len(prompts)} real={sum(i is not None for i in ids)} max_new_tokens={budget}',flush=True)
    started=time.time()
    out=runtime.generate_in_chunks(rollout,prompts,[b['image'] for b in prepared],cfg,CHUNKS,-2000,host_config=config)
    elapsed=time.time()-started
    terminated=getattr(out,'terminated',None)
    records=[]
    for j,(idx,b,text,tokens,prompt) in enumerate(zip(ids,prepared,out.text,out.tokens,prompts,strict=True)):
        if idx is None:continue
        answer=extract_boxed_content(text)
        records.append(dict(index=idx,prompt=prompt,output=text,answer=answer,ground_truth=b['label'][0],correct=geo3k.answer_reward(text,b['label'][0]),format=geo3k.format_reward(text),generated_tokens=len(tokens),truncated=(not bool(terminated[j]) if terminated is not None else len(tokens)>=budget),extraction_failed=(not answer or answer=='None'),manifest_sha256=manifest,max_new_tokens=budget,jax_rank=rank))
    body=''.join(json.dumps(r)+'\n' for r in records)
    local=R/'evaluation'/'diag4096'/f'rank-{rank}.jsonl';local.parent.mkdir(parents=True,exist_ok=True)
    tmp=local.with_suffix('.tmp');tmp.write_text(body);tmp.replace(local)
    receipt=dict(rank=rank,rows=len(records),generation_seconds=elapsed,local=str(local),uploaded=None)
    try:
        from google.cloud import storage
        from checkpoint_archive import checked_bucket
        bucket,_=checked_bucket(storage.Client(),protocol['recovery']['bucket'])
        blob=bucket.blob(protocol['experiment_id']+f'/evaluation/diag4096/rank-{rank}.jsonl')
        blob.upload_from_string(body,content_type='application/jsonl',if_generation_match=0)
        receipt['uploaded']='gs://'+bucket.name+'/'+blob.name
    except Exception as exc:
        receipt['upload_error']=repr(exc)[:500]
    (local.parent/f'rank-{rank}.receipt.json').write_text(json.dumps(receipt))
    print('DIAG_EVAL_WRITTEN='+json.dumps(receipt),flush=True)
    runtime.host_barrier(config,'diag4096_written')
    print('DIAG_EVAL_COMPLETE; stopping before training',flush=True)
    sys.exit(0)

parity_eval.evaluate=evaluate
from qwen3vl.grpo.runner import main
main()
raise SystemExit('runner returned without running the diagnostic evaluation')
