"""GSM8K test / MATH-500 evaluation of SFT80-RLVR step 153: standard protocol (keys gsm8k, math500) and the labeled RL-training-prompt variant (keys gsm8k_rl, math500_rl)."""
import hashlib,json,os,re,sys,time,subprocess
from pathlib import Path
from decimal import Decimal,InvalidOperation
R=Path(__file__).parent
RT=Path('/home/rebecca/gemma4-cot6144-eval-runtime')
TASK=json.loads((R/'task.json').read_text())
STEP=TASK['step']
CKPT=TASK['checkpoint']
REV='cc79eb8b0172849875f9dd767946113dc9c40d28'
BATCH=int(TASK.get('shard_size',8));NEW=6144;PREFILL=2048

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def atomic(p,v):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n');t.replace(p)
def numeric(text):
 matches=re.findall(r'####\s*(-?[\d,]+(?:\.\d+)?)',text) or re.findall(r'\\boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}',text) or re.findall(r'-?\d[\d,]*(?:\.\d+)?',text)
 try:return str(Decimal(matches[-1].replace(',',''))) if matches else None
 except InvalidOperation:return None

def completion(raw,prompt,stops):
 if raw[:len(prompt)]!=prompt:raise ValueError('Generated tokens do not contain the expected prompt prefix')
 tokens=raw[len(prompt):]
 if not 0<len(tokens)<=NEW:raise ValueError('Invalid completion length')
 end=next((i for i,x in enumerate(tokens) if x in stops),len(tokens))
 return tokens[:end],('stop' if end<len(tokens) else 'length')

def main():
 if STEP==0:
  receipts=json.loads((R/'upload-receipts.json').read_text());assert {x['step'] for x in receipts}=={80,160,233} and all(x['integrity_verified'] and x['repo']=='dureduck/gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916' for x in receipts)
 import jax,numpy as np,wandb,importlib.metadata
 from transformers import AutoTokenizer
 from google.cloud import storage
 sys.path.insert(0,str(RT/'maxtext/src'))
 PROCESS_INDEX=jax.process_index();PROCESS_COUNT=jax.process_count();DEVICE_COUNT=jax.device_count();LOCAL_DEVICE_COUNT=jax.local_device_count()
 expected_processes=int(TASK.get('process_count',1));expected_devices=int(TASK.get('device_count',8))
 assert PROCESS_COUNT==expected_processes and DEVICE_COUNT==expected_devices and LOCAL_DEVICE_COUNT==int(TASK.get('local_device_count',8 if expected_processes==1 else 4)),(PROCESS_INDEX,PROCESS_COUNT,DEVICE_COUNT,LOCAL_DEVICE_COUNT,TASK.get('topology'))
 IS_COORDINATOR=(PROCESS_INDEX==0)
 from maxtext import pyconfig
 from maxtext.inference.offline_engine import OfflineEngine,InputData
 # Multi-host determinism (2026-10-03): upstream frees decode slots in a per-host background
 # detokenization thread, so hosts can choose prefill vs decode differently and dispatch
 # different programs ("unexpected peer ... different launch id"; v5p-64 attempt 9ba3b5ff,
 # human233 on v6e-32). Drain detokenization synchronously before every scheduling decision so
 # all hosts act on identical replicated tokens. Greedy outputs are unchanged.
 from maxtext.inference import offline_engine as _oe
 def _sync_continuous_batching(self,data):
  def drain():
   self.running=False;self.background_detokenization()
  for row in data:
   while not self.empty_decode_slots:
    self.decode();drain()
   slot=self.empty_decode_slots.pop()
   self.prefill_helper.process(model_params=self.params,decode_state=self.decode_state,decode_slot=slot,input_id=row.id,input_tokens_padded=row.tokens,input_true_length=row.true_length,prefill_done=self.prefill_done)
   drain()
  self.prefill_helper.finalize(self.params,self.decode_state,self.prefill_done);drain()
  while not all(value is None for value in self.slot_to_id.values()):
   self.decode();drain()
  self.running=False
 _oe.InferenceWorker._run_continuous_batching=_sync_continuous_batching
 actual_revision=subprocess.check_output(['git','-C',str(RT/'maxtext'),'rev-parse','HEAD'],text=True).strip() if (RT/'maxtext/.git').exists() else (RT/'maxtext/.source-revision').read_text().strip()
 assert actual_revision==REV
 region=TASK.get('region','europe-west4');assert region in ['europe-west4','us-east5','us-central1']
 bucket_name={'europe-west4':'rebecca_europe_west4','us-east5':'rebecca_east5','us-central1':'rebecca_central1'}[region]
 b=storage.Client().bucket(bucket_name);b.reload(timeout=30);assert b.location.upper()==region.upper()
 def upload_result(path,job,protocol,rows,wandb_url):
  digest=sha(path)
  name='/'.join([
   'afterpretraining/evaluations/gemma4-sft80-rlvr-step153-eval-20261004/shards',
   f"step-{STEP}",job['dataset'],f"batch-{job['start']:04d}",
   f"{job['lease']}-{digest}.json"])
  blob=b.blob(name)
  blob.upload_from_filename(str(path),if_generation_match=0,checksum='crc32c',timeout=180)
  blob.reload()
  return dict(lease=job['lease'],dataset=job['dataset'],start=job['start'],
   uri='gs://'+b.name+'/'+name,bucket=b.name,object=name,
   bucket_region=region,generation=int(blob.generation),bytes=int(blob.size),
   sha256=digest,protocol_hash=protocol['protocol_hash'],completed_at=time.time(),
   indexes=[r['index'] for r in rows],rows_count=len(rows),
   correct=sum(1 for r in rows if r['correct']),
   truncated=sum(1 for r in rows if r['finish_reason']=='length'),
   extraction_failures=sum(1 for r in rows if r['extraction_failure']),
   wandb_url=wandb_url,checkpoint_step=STEP,max_new_tokens=NEW,
   stop_token_ids=protocol['stop_token_ids'])
 tok=AutoTokenizer.from_pretrained(R/'tokenizer',local_files_only=True);tok.chat_template=(R/'chat_template.jinja').read_text()
 stops=sorted(set([int(tok.eos_token_id),int(tok.convert_tokens_to_ids('<turn|>'))]));assert all(tok.convert_ids_to_tokens(x) in ['<eos>','<turn|>'] for x in stops)
 overrides=['model_name=gemma4-26b','use_multimodal=false','scan_layers=false','tokenizer_path=/home/rebecca/gemma4-cot6144-eval-20260919/tokenizer',f'load_parameters_path={CKPT}','attention=dot_product','sparse_matmul=true','megablox=true','dtype=bfloat16','weight_dtype=bfloat16',f"ici_fsdp_parallelism={int(TASK.get('ici_fsdp_parallelism',1))}",f"ici_expert_parallelism={int(TASK.get('ici_expert_parallelism',4))}",f"ici_tensor_parallelism={int(TASK.get('ici_tensor_parallelism',2))}",'allow_split_physical_axes=true','num_vocab_tiling=16',f"per_device_batch_size={TASK.get('per_device_batch_size',1)}",'skip_jax_distributed_system=true',f'max_prefill_predict_length={PREFILL}',f'max_target_length={PREFILL+NEW}','decode_sampling_strategy=greedy','return_log_prob=true','async_checkpointing=false','quantize_kvcache=false']
 if STEP==0:overrides+=['checkpoint_storage_use_ocdbt=false','checkpoint_storage_use_zarr3=false']
 specs={}
 BASE={'gsm8k':'gsm8k','math500':'math500','gsm8k_rl':'gsm8k','math500_rl':'math500'};VARIANT={'gsm8k':'standard','math500':'standard','gsm8k_rl':'rl_training_system_prompt','math500_rl':'rl_training_system_prompt'}
 RL_SYSTEM='You are given a math problem. Solve it carefully. Put your reasoning between <reasoning> and </reasoning>. Then put only the final numerical answer between <answer> and </answer>.'
 for key in TASK['datasets']:
  base,variant=BASE[key],VARIANT[key]
  rows=json.loads((R/(base+'.json')).read_text());source=json.loads((R/(base+'-source.json')).read_text());assert sha(R/(base+'.json'))==source['normalized_sha256']
  # Standard keys: the protocol of gemma4-eval-minishards-20260919 / gemma4-grpo-stopturn4096-fp32-eval-20261003.
  # *_rl keys (LABELED VARIANT): the RL training prompt -- gsm8k_rl_messages.json SYSTEM_PROMPT + blank line + question, no
  # \boxed suffix -- as in gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003 and ...-fp32-math500-rlprompt-20261004.
  suffix='' if (base=='gsm8k' or variant!='standard') else '\nPlease reason step by step, and put your final answer within \\boxed{}.'
  if variant=='standard':prompts=[tok.apply_chat_template([dict(role='user',content=x['question']+suffix)],tokenize=False,add_generation_prompt=True) for x in rows]
  else:prompts=[tok.apply_chat_template([dict(role='user',content=RL_SYSTEM+'\n\n'+x['question'])],tokenize=False,add_generation_prompt=True) for x in rows]
  ids=tok(prompts,add_special_tokens=False)['input_ids'];assert max(map(len,ids))<=PREFILL
  protocol=dict(experiment=TASK['experiment'],checkpoint=CKPT,checkpoint_step=STEP,checkpoint_provenance=json.loads((R/'checkpoint-source.json').read_text()),dataset=source,shots=0,seed=0,thinking_mode='native SFT chat template; no extra thinking prefix',dataset_key=key,prompt_variant=variant,rl_system_prompt=RL_SYSTEM if variant!='standard' else None,checkpoint_tree_prefix=TASK.get('checkpoint_tree_prefix'),prompt_suffix=suffix,prompt_hash=canonical(prompts),template_sha256=sha(R/'chat_template.jinja'),max_new_tokens=NEW,max_prefill_tokens=PREFILL,max_context=PREFILL+NEW,decoding='greedy',temperature=0,stop_token_ids=stops,stop_strings=[],metric='numeric exact match' if base=='gsm8k' else 'mathematical equivalence',extraction='#### then numeric boxed answer then last number' if base=='gsm8k' else ('Math-Verify LatexExtractionConfig + ExprExtractionConfig; no_fallback; first_match' if variant=='standard' else 'RL-prompt variant: if an <answer>...</answer> block is present, its last block is scored as $\\boxed{content}$, else the full text; then Math-Verify LatexExtractionConfig + ExprExtractionConfig; no_fallback; first_match'),scoring_versions=json.loads((R/'scoring-versions.json').read_text()),evaluator_sha256=TASK['reference_evaluator_sha256'],attention_sha256=sha(RT/'maxtext/src/maxtext/layers/attentions.py'),attention_op_sha256=sha(RT/'maxtext/src/maxtext/layers/attention_op.py'),scorer_sha256=sha(R/'scoring_worker.py'),maxtext_revision=REV,engine_sha256=sha(RT/'maxtext/src/maxtext/inference/offline_engine.py'),maxengine_sha256=sha(RT/'maxtext/src/maxtext/inference/maxengine/maxengine.py'),precision='bfloat16 weights/compute/KV',batch=BATCH,topology=dict(type=TASK.get('accelerator','v6e-8'),workers=PROCESS_COUNT,devices=DEVICE_COUNT,local_devices=LOCAL_DEVICE_COUNT,fsdp=int(TASK.get('ici_fsdp_parallelism',1)),ep=int(TASK.get('ici_expert_parallelism',4)),tp=int(TASK.get('ici_tensor_parallelism',2))),overrides=overrides,versions={n:importlib.metadata.version(n) for n in ['jax','jaxlib','flax','orbax-checkpoint','transformers','google-jetstream','tensorflow','tensorflow-text']})
  protocol['protocol_hash']=canonical(protocol);out=R/key;out.mkdir(exist_ok=True)
  reference=R/(key+'-reference-protocol.json')
  if reference.exists():
   old=json.loads(reference.read_text())
   # User permits protocol differences across resumed minishards.
   # Keep the actual current manifest; never relabel new results as the old protocol.
   atomic(out/'prior-protocol.json',old)
  atomic(out/'protocol.json',protocol)
  atomic(out/'execution-manifest.json',dict(protocol_hash=protocol['protocol_hash'],worker_evaluator_sha256=sha(__file__),scheduling='centrally fenced eight-example minishards',worker=os.environ['TPU_NAME'],task=TASK,created_at=time.time()))
  atomic(out/'prompt-preview.json',dict(prompt=prompts[0],tokens=len(ids[0]),stops=stops))
  specs[key]=(rows,prompts,ids,protocol,out)
 run=wandb.init(entity='yec01764',project='gsm8k-grpo-maxtext-tunix',id=TASK['wandb_id'],name=TASK['wandb_id'],resume='allow',allow_val_change=True,config={k:v[3] for k,v in specs.items()}) if IS_COORDINATOR else None
 wandb_url=run.url if run else TASK.get('wandb_url','')
 if IS_COORDINATOR:atomic(R/'wandb.json',dict(url=run.url,id=run.id));print('WANDB_URL='+run.url,flush=True)
 def status(phase,**kw):atomic(R/'progress.json',dict(phase=phase,updated_at=time.time(),checkpoint_step=STEP,wandb_url=wandb_url,process_index=PROCESS_INDEX,process_count=PROCESS_COUNT,device_count=DEVICE_COUNT,**kw))
 status('LOADING_CHECKPOINT',completed=0,total=TASK['total'])
 effective_overrides=list(overrides)
 if TASK.get('hf_receipt'):
  sys.path.insert(0,'/home/rebecca/gemma4-sft80-rlvr-step153-eval-20261004')
  from restore_hf import restore
  status('DOWNLOADING_CHECKPOINT',completed=0,total=TASK['total'])
  actual_checkpoint,receipt=restore(TASK['hf_receipt'])
  atomic(R/'checkpoint-restore.json',dict(**receipt,local_path=actual_checkpoint,canonical_checkpoint=CKPT))
  effective_overrides=[('load_parameters_path='+actual_checkpoint) if x.startswith('load_parameters_path=') else x for x in overrides]
  for key,(_,_,_,protocol,out) in specs.items():
   execution=json.loads((out/'execution-manifest.json').read_text());execution['checkpoint_restore']=receipt;execution['resolved_checkpoint']=actual_checkpoint;atomic(out/'execution-manifest.json',execution)
  status('LOADING_CHECKPOINT',completed=0,total=TASK['total'])
 if TASK.get('checkpoint_tree_prefix'):
  # GRPO actor checkpoints nest the model under the RL wrapper's key ('base');
  # restore that subtree into the unchanged inference model.
  from flax import nnx
  from maxtext.common import checkpointing
  prefix=TASK['checkpoint_tree_prefix'];original=checkpointing.load_params_from_path
  def load_prefixed(path,abstract,*args,**kwargs):
   is_nnx=isinstance(abstract,nnx.State);want=abstract.to_pure_dict() if is_nnx else abstract
   weights=original(path,{prefix:want},*args,**kwargs)[prefix]
   if is_nnx:nnx.replace_by_pure_dict(abstract,weights);return abstract
   return weights
  checkpointing.load_params_from_path=load_prefixed
 cfg=pyconfig.initialize(['evaluate.py',str(RT/'maxtext/src/maxtext/configs/base.yml'),*effective_overrides])
 atomic(R/'resolved-config.json',json.loads(json.dumps((cfg.model_dump() if hasattr(cfg,'model_dump') else cfg.get_keys()),default=str)))
 engine=OfflineEngine(cfg,enable_batch_prefill=False,tokenizer=tok,eos_ids=stops);assert engine.max_decode_length==NEW
 env=os.environ.copy();env['PYTHONPATH']=str(R/'scoring-deps')
 scorer=subprocess.Popen([sys.executable,str(R/'scoring_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
 def request(q):
  scorer.stdin.write(json.dumps(q)+'\n');scorer.stdin.flush();line=scorer.stdout.readline()
  if not line:raise RuntimeError('Math scorer exited')
  r=json.loads(line)
  if 'error' in r:raise RuntimeError(r['error'])
  return r['value']
 total_done=0;seen=set()
 while True:
   status('WAITING_FOR_MINISHARD',completed=total_done,total=TASK['total'])
   assignment=R/'assignment.json'
   while not assignment.exists():
    if (R/'drain').exists():
     status('DRAINED',completed=total_done,total=TASK['total']);
     if run:run.finish()
     scorer.terminate();return
    time.sleep(1)
   job=json.loads(assignment.read_text())
   if job['lease'] in seen:time.sleep(1);continue
   key=job['dataset'];start=job['start'];rows,prompts,ids,protocol,out=specs[key]
   _starts=[];_s=0
   while _s<len(rows):_starts.append(_s);_s+=[size for first,size in TASK['shard_rules'] if first<=_s][-1]
   assert start in _starts,(start,'not a shard start under',TASK['shard_rules'])
   size=int(job.get('size') or [size for first,size in TASK['shard_rules'] if first<=start][-1])
   # A job may cover several adjacent shard units (user 2026-10-04: 32-question jobs on the v5p-64); it must end on a unit boundary.
   assert start+size>=len(rows) or start+size in _starts,(start,size)
   indexes=list(range(start,min(start+size,len(rows))))
   status('EVALUATING',dataset=key,completed=total_done,total=TASK['total'],batch_start=start,lease=job['lease'])
   inputs=[InputData(id=str(i),tokens=np.asarray(ids[i],dtype=np.int32),true_length=len(ids[i])) for i in indexes]
   outputs=engine.batch_inference(inputs,desc=f'{key} {start}');by={int(o.index):o for o in outputs};assert set(by)==set(indexes)
   rs=[]
   for i in indexes:
    o=by[i];assert o.prompt_length==len(ids[i]);tokens,reason=completion([int(x) for x in o.token_ids],ids[i],stops);text=tok.decode(tokens,skip_special_tokens=True)
    if BASE[key]=='gsm8k':pred=numeric(text);gold=numeric(rows[i]['answer']);assert gold is not None;correct=pred is not None and Decimal(pred)==Decimal(gold)
    else:
     # RL-prompt variant (labeled): the model answers in <answer>...</answer>, not \\boxed{}; score the last answer block as boxed.
     scored=text
     if VARIANT[key]!='standard':
      _tags=re.findall(r'<answer>(.*?)</answer>',text,flags=re.S);scored=('$\\boxed{'+_tags[-1].strip()+'}$') if _tags else text
     gold='$\\boxed{'+rows[i]['answer']+'}$';pred=request(dict(op='parse',text=scored));correct=bool(pred) and request(dict(op='verify',gold=gold,pred=scored))
    # Log-prob of each sampled completion token (greedy), aligned with completion_token_ids, kept for later analysis.
    raw_n=len(o.token_ids)-o.prompt_length;lp=np.asarray(o.logprobs).reshape(-1)
    completion_logprobs=[round(float(x),6) for x in lp[len(lp)-raw_n:][:len(tokens)]] if o.logprobs is not None and len(lp)>=raw_n>=len(tokens) else None
    rs.append(dict(index=i,question=rows[i]['question'],reference=rows[i]['answer'],prompt=prompts[i],generated_text=text,completion_token_ids=tokens,completion_logprobs=completion_logprobs,generated_tokens=len(tokens),finish_reason=reason,predicted=pred,correct=bool(correct),extraction_failure=pred is None,protocol_hash=protocol['protocol_hash']))
   f=out/f'batch-{start:04d}.jsonl';tmp=f.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rs));tmp.replace(f)
   total_done+=len(rs);seen.add(job['lease'])
   correct=sum(x['correct'] for x in rs)
   
   if run:run.log({key+'/shard_correct':correct,key+'/shard_total':len(rs),key+'/batch_start':start,'completed':total_done})
   if IS_COORDINATOR:
    result_path=R/'result.json'
    atomic(result_path,dict(lease=job['lease'],dataset=key,start=start,rows=rs,protocol=protocol,execution=json.loads((out/'execution-manifest.json').read_text()),wandb_url=wandb_url,completed_at=time.time()))
    atomic(R/'result-ref.json',upload_result(result_path,job,protocol,rs,wandb_url))
   status('SHARD_COMPLETE',dataset=key,completed=total_done,total=TASK['total'],batch_start=start,lease=job['lease'])
   print(f'EVAL_PROGRESS dataset={key} completed={total_done} batch_start={start} correct={correct} process={PROCESS_INDEX}',flush=True)
   # Controller acknowledges collection before this worker accepts another lease.
   while assignment.exists() and json.loads(assignment.read_text())['lease']==job['lease']:time.sleep(1)
if __name__=='__main__':main()
