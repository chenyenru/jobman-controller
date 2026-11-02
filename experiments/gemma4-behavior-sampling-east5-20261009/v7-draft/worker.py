"""Behavior-sampling worker for gemma4-behavior-sampling-east5-20261009.

8 samples per question at temperature 1 (full distribution) on a fixed 200+200 GSM8K test / MATH-500 subset, saving per
token the chosen-token log-prob, entropy and stop probability. Prompts, stops, budgets and scorers are those of
gemma4-sft80-rlvr-step153-eval-20261004 (keys gsm8k/math500 standard; gsm8k_rl/math500_rl labeled RL-prompt variant).
"""
import hashlib,io,json,os,re,sys,time,subprocess
from pathlib import Path
from decimal import Decimal,InvalidOperation
R=Path(__file__).parent
RT=Path('/home/rebecca/gemma4-cot6144-eval-runtime')
TASK=json.loads((R/'task.json').read_text())
CK=TASK['checkpoint_label'];CKPT=TASK['checkpoint']
E='gemma4-behavior-sampling-east5-20261009'
REV='cc79eb8b0172849875f9dd767946113dc9c40d28'
NEW=6144;PREFILL=2048;SAMPLES=8;TEMPERATURE=1.0;SMOKE_NEW=256
DATASET_CODE={'gsm8k':1,'math500':2}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def atomic(p,v):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n');t.replace(p)
def numeric(text):
 matches=re.findall(r'####\s*(-?[\d,]+(?:\.\d+)?)',text) or re.findall(r'\\boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}',text) or re.findall(r'-?\d[\d,]*(?:\.\d+)?',text)
 try:return str(Decimal(matches[-1].replace(',',''))) if matches else None
 except InvalidOperation:return None

def main():
 manifest=json.loads((R/'protocol-manifest.json').read_text());MH=canonical(manifest)
 assert MH==TASK['manifest_hash'],('protocol manifest hash mismatch',MH,TASK['manifest_hash'])
 assert sha(R/'subset.json')==manifest['subset']['sha256'] and sha(R/'evaluate.py')==manifest['code']['worker_sha256'] and sha(R/'behavior_sampling.py')==manifest['code']['behavior_sampling_sha256']
 subset=json.loads((R/'subset.json').read_text())
 import jax,numpy as np,wandb,importlib.metadata
 from transformers import AutoTokenizer
 from google.cloud import storage
 sys.path.insert(0,str(RT/'maxtext/src'));sys.path.insert(0,str(R))
 PROCESS_INDEX=jax.process_index();PROCESS_COUNT=jax.process_count();DEVICE_COUNT=jax.device_count();LOCAL_DEVICE_COUNT=jax.local_device_count()
 assert PROCESS_COUNT==int(TASK['process_count']) and DEVICE_COUNT==int(TASK['device_count']) and LOCAL_DEVICE_COUNT==int(TASK['local_device_count']),(PROCESS_INDEX,PROCESS_COUNT,DEVICE_COUNT,LOCAL_DEVICE_COUNT)
 IS_COORDINATOR=(PROCESS_INDEX==0)
 from maxtext import pyconfig
 from maxtext.inference.offline_engine import OfflineEngine,InputData
 import behavior_sampling as BS
 actual_revision=subprocess.check_output(['git','-C',str(RT/'maxtext'),'rev-parse','HEAD'],text=True).strip() if (RT/'maxtext/.git').exists() else (RT/'maxtext/.source-revision').read_text().strip()
 assert actual_revision==REV
 for path,k in [('layers/attentions.py','attention_sha256'),('layers/attention_op.py','attention_op_sha256'),('inference/offline_engine.py','engine_sha256'),('inference/maxengine/maxengine.py','maxengine_sha256'),('inference/inference_utils.py','inference_utils_sha256')]:
  assert sha(RT/'maxtext/src/maxtext'/path)==manifest['code'][k],path
 region=TASK['region'];assert region=='us-east5'
 b=storage.Client().bucket('rebecca_east5');b.reload(timeout=30);assert b.location.upper()=='US-EAST5'
 tok=AutoTokenizer.from_pretrained(R/'tokenizer',local_files_only=True);tok.chat_template=(R/'chat_template.jinja').read_text()
 assert sha(R/'chat_template.jinja')==manifest['prompt']['chat_template_sha256']
 stops=sorted(set([int(tok.eos_token_id),int(tok.convert_tokens_to_ids('<turn|>'))]));assert stops==[1,106] and all(tok.convert_ids_to_tokens(x) in ['<eos>','<turn|>'] for x in stops)
 overrides=['model_name=gemma4-26b','use_multimodal=false','scan_layers=false','tokenizer_path=/home/rebecca/gemma4-cot6144-eval-20260919/tokenizer',f'load_parameters_path={CKPT}','attention=dot_product','sparse_matmul=true','megablox=true','dtype=bfloat16','weight_dtype=bfloat16',f"ici_fsdp_parallelism={int(TASK['ici_fsdp_parallelism'])}",f"ici_expert_parallelism={int(TASK['ici_expert_parallelism'])}",f"ici_tensor_parallelism={int(TASK['ici_tensor_parallelism'])}",'allow_split_physical_axes=true','num_vocab_tiling=16',f"per_device_batch_size={TASK['per_device_batch_size']}",'skip_jax_distributed_system=true',f'max_prefill_predict_length={PREFILL}',f'max_target_length={PREFILL+NEW}','decode_sampling_strategy=greedy','return_log_prob=true','async_checkpointing=false','quantize_kvcache=false']+list(TASK.get('restore_overrides') or [])
 # Manifest v7 (user 2026-10-10): on topologies where the controller sets cache_batch_sharded (v6e-32), shard the decode KV
 # cache's batch axis like decode_batch, so a whole-slice batch fits (cache_batch is unsharded in base.yml). Same math per sequence.
 if TASK.get('cache_batch_sharded'):overrides.append("logical_axis_rules=[['cache_batch',['data','fsdp','fsdp_transpose','expert']]]")
 BASE={'gsm8k':'gsm8k','math500':'math500','gsm8k_rl':'gsm8k','math500_rl':'math500'};VARIANT={'gsm8k':'standard','math500':'standard','gsm8k_rl':'rl_training_system_prompt','math500_rl':'rl_training_system_prompt'}
 RL_SYSTEM=manifest['prompt']['rl_system_prompt'];STD_SUFFIX=manifest['prompt']['math500_standard_suffix']
 specs={}
 for key in TASK['datasets']:
  base,variant=BASE[key],VARIANT[key]
  rows=json.loads((R/(base+'.json')).read_text());source=json.loads((R/(base+'-source.json')).read_text());assert sha(R/(base+'.json'))==source['normalized_sha256']==manifest['data'][base]['normalized_sha256']
  idx=subset[base]['indices'];assert len(idx)==200
  suffix='' if (base=='gsm8k' or variant!='standard') else STD_SUFFIX
  if variant=='standard':prompts={i:tok.apply_chat_template([dict(role='user',content=rows[i]['question']+suffix)],tokenize=False,add_generation_prompt=True) for i in idx}
  else:prompts={i:tok.apply_chat_template([dict(role='user',content=RL_SYSTEM+'\n\n'+rows[i]['question'])],tokenize=False,add_generation_prompt=True) for i in idx}
  ids={i:tok(prompts[i],add_special_tokens=False)['input_ids'] for i in idx};assert max(map(len,ids.values()))<=PREFILL
  protocol=dict(experiment=E,manifest_hash=MH,checkpoint_label=CK,checkpoint=CKPT,checkpoint_provenance=json.loads((R/'checkpoint-source.json').read_text()),dataset=source,subset_sha256=manifest['subset']['sha256'],dataset_key=key,prompt_variant=variant,prompt_suffix=suffix,rl_system_prompt=RL_SYSTEM if variant!='standard' else None,prompt_hash=canonical([prompts[i] for i in idx]),template_sha256=sha(R/'chat_template.jinja'),shots=0,samples_per_question=SAMPLES,sample_seeds=list(range(SAMPLES)),temperature=TEMPERATURE,top_k=None,top_p=None,sampling_key='fold_in(fold_in(PRNGKey(seed), uid), t); uid=dataset_code*100000+dataset_index; t=completion token index',max_new_tokens=NEW,max_prefill_tokens=PREFILL,max_context=PREFILL+NEW,stop_token_ids=stops,metric='numeric exact match' if base=='gsm8k' else 'mathematical equivalence',extraction=manifest['scoring'][key],scoring_versions=json.loads((R/'scoring-versions.json').read_text()),scorer_sha256=sha(R/'scoring_worker.py'),maxtext_revision=REV,behavior_sampling_sha256=sha(R/'behavior_sampling.py'),worker_sha256=sha(R/'evaluate.py'),precision='bfloat16 weights/compute/KV; logits fp32 (cast_logits_to_fp32)',checkpoint_tree_prefix=TASK.get('checkpoint_tree_prefix'),topology=dict(type=TASK['accelerator'],workers=PROCESS_COUNT,devices=DEVICE_COUNT,local_devices=LOCAL_DEVICE_COUNT,fsdp=int(TASK['ici_fsdp_parallelism']),ep=int(TASK['ici_expert_parallelism']),tp=int(TASK['ici_tensor_parallelism']),per_device_batch_size=TASK['per_device_batch_size']),overrides=overrides,prng_impl=str(jax.config.jax_default_prng_impl),versions={n:importlib.metadata.version(n) for n in ['jax','jaxlib','flax','orbax-checkpoint','transformers','google-jetstream']})
  protocol['protocol_hash']=canonical(protocol);out=R/key;out.mkdir(exist_ok=True)
  atomic(out/'protocol.json',protocol);atomic(out/'prompt-preview.json',dict(index=idx[0],prompt=prompts[idx[0]],tokens=len(ids[idx[0]]),stops=stops))
  specs[key]=(rows,idx,prompts,ids,protocol,out)
 run=wandb.init(entity='yec01764',project='gemma4-behavior-sampling',id=TASK['wandb_id'],name=TASK['wandb_id'],resume='allow',allow_val_change=True,config=dict(manifest_hash=MH,checkpoint_label=CK,checkpoint=CKPT,accelerator=TASK['accelerator'],protocols={k:v[4] for k,v in specs.items()})) if IS_COORDINATOR else None
 if run:run.summary['manifest_hash']=MH
 wandb_url=run.url if run else ''
 if IS_COORDINATOR:atomic(R/'wandb.json',dict(url=run.url,id=run.id));print('WANDB_URL='+run.url,flush=True)
 def status(phase,**kw):atomic(R/'progress.json',dict(phase=phase,updated_at=time.time(),checkpoint_label=CK,wandb_url=wandb_url,process_index=PROCESS_INDEX,process_count=PROCESS_COUNT,manifest_hash=MH,**kw))
 status('LOADING_CHECKPOINT',completed=0)
 if TASK.get('checkpoint_tree_prefix'):
  # GRPO actor checkpoints nest the model under the RL wrapper's key ('base'); restore that subtree (as in the step-153 eval).
  from flax import nnx
  from maxtext.common import checkpointing
  prefix=TASK['checkpoint_tree_prefix'];original=checkpointing.load_params_from_path
  def load_prefixed(path,abstract,*args,**kwargs):
   is_nnx=isinstance(abstract,nnx.State);want=abstract.to_pure_dict() if is_nnx else abstract
   weights=original(path,{prefix:want},*args,**kwargs)[prefix]
   if is_nnx:nnx.replace_by_pure_dict(abstract,weights);return abstract
   return weights
  checkpointing.load_params_from_path=load_prefixed
 cfg=pyconfig.initialize(['evaluate.py',str(RT/'maxtext/src/maxtext/configs/base.yml'),*overrides])
 atomic(R/'resolved-config.json',json.loads(json.dumps((cfg.model_dump() if hasattr(cfg,'model_dump') else cfg.get_keys()),default=str)))
 engine=OfflineEngine(cfg,enable_batch_prefill=False,tokenizer=tok,eos_ids=stops);assert engine.max_decode_length==NEW
 runner=BS.Runner(engine,TEMPERATURE,stops);assert runner.batch==int(TASK['decode_batch']),(runner.batch,TASK['decode_batch'])
 def hbm():
  st=[d.memory_stats() or {} for d in jax.local_devices()]
  return dict(bytes_in_use=max(s.get('bytes_in_use',0) for s in st),peak_bytes_in_use=max(s.get('peak_bytes_in_use',0) for s in st),bytes_limit=min(s.get('bytes_limit',0) or 1<<62 for s in st),at=time.time())
 memory=dict(after_init=hbm(),decode_batch=runner.batch,per_device_batch_size=TASK['per_device_batch_size']);atomic(R/'memory.json',memory)
 print(f'COT_PHASE=CHECKPOINT_LOADED decode_batch={runner.batch} HBM_AFTER_INIT={json.dumps(memory["after_init"])}',flush=True)
 headroom_checked=False
 # Fail fast when weights + KV cache alone already exceed the headroom (decode batch 32 used 95.0 of 102.8 GB/chip at init).
 if memory['after_init']['bytes_in_use']/memory['after_init']['bytes_limit']>float(TASK.get('hbm_headroom',0.85)):
  raise RuntimeError(f"HBM_HEADROOM_EXCEEDED after init: {memory['after_init']['bytes_in_use']}/{memory['after_init']['bytes_limit']} at decode batch {runner.batch}")
 env=os.environ.copy();env['PYTHONPATH']=str(R/'scoring-deps')
 scorer=subprocess.Popen([sys.executable,str(R/'scoring_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
 def request(q):
  scorer.stdin.write(json.dumps(q)+'\n');scorer.stdin.flush();line=scorer.stdout.readline()
  if not line:raise RuntimeError('Math scorer exited')
  r=json.loads(line)
  if 'error' in r:raise RuntimeError(r['error'])
  return r['value']
 def make_items(key,qs,seeds):
  ids=specs[key][3];base=BASE[key]
  data=engine.prepare_data([InputData(id=f'{q}:{s}',tokens=np.asarray(ids[q],dtype=np.int32),true_length=len(ids[q])) for q in qs for s in seeds])
  return [dict(id=d.id,tokens=d.tokens,true_length=d.true_length,seed=int(d.id.split(':')[1]),uid=DATASET_CODE[base]*100000+int(d.id.split(':')[0])) for d in data]
 verified=(R/'patch-verification.json').exists() or not TASK.get('verify_patch')
 total_done=0;seen=set()
 while True:
  status('WAITING_FOR_MINISHARD',completed=total_done)
  assignment=R/'assignment.json'
  while not assignment.exists():
   if (R/'drain').exists():
    status('DRAINED',completed=total_done)
    if run:run.finish()
    scorer.terminate();return
   time.sleep(1)
  job=json.loads(assignment.read_text())
  if job['lease'] in seen:time.sleep(1);continue
  key=job['dataset'];start=int(job['start']);size=int(job['size']);rows,idx,prompts,ids,protocol,out=specs[key]
  assert job['checkpoint_label']==CK and start%int(TASK['unit_questions'])==0 and 0<=start<start+size<=len(idx)
  qs=idx[start:start+size]
  if not verified:
   # Patch check inside the first real attempt (AGENTS.md): greedy over 2 questions, upstream calls vs patched calls.
   status('VERIFYING_PATCH',completed=total_done)
   # v3: every run starts from a fresh decode state (v2 showed greedy logits depend on what other slots hold: run-to-run
   # log-prob differences up to 0.1 nats with identical executables). a = patch off, a2 = patch off again (control),
   # c = patch on with an exact per-step check that the post program returns the forward step's own token and log-prob.
   items=make_items(key,qs[:2],[0])
   runner.reset_state();a=runner.run(items,mode='greedy',stats_on=False,max_new=SMOKE_NEW)
   runner.reset_state();a2=runner.run(items,mode='greedy',stats_on=False,max_new=SMOKE_NEW)
   runner.reset_state();runner.check_steps=True;c=runner.run(items,mode='greedy',stats_on=True,max_new=SMOKE_NEW);runner.check_steps=False
   runner.reset_state()
   same=all(a[i['id']]['tokens']==c[i['id']]['tokens'] for i in items)
   control_same=all(a[i['id']]['tokens']==a2[i['id']]['tokens'] for i in items)
   step_exact=runner.step_checks>0 and runner.step_token_mismatches==0 and runner.step_logprob_maxdiff<=1e-5
   ent=[x for i in items for x in c[i['id']]['entropy']];st=[x for i in items for x in c[i['id']]['stop_prob']];lp=[x for i in items for x in c[i['id']]['logprob']]
   def _div(x,y):return next((k for k,(u,v) in enumerate(zip(x,y)) if u!=v),None if len(x)==len(y) else min(len(x),len(y)))
   pv=dict(identical_greedy_tokens=same,questions=qs[:2],dataset=key,max_new_tokens=SMOKE_NEW,tokens=[len(a[i['id']]['tokens']) for i in items],
           first_divergence=[_div(a[i['id']]['tokens'],c[i['id']]['tokens']) for i in items],control_identical=control_same,control_first_divergence=[_div(a[i['id']]['tokens'],a2[i['id']]['tokens']) for i in items],step_checks=runner.step_checks,step_token_mismatches=runner.step_token_mismatches,step_logprob_maxdiff=runner.step_logprob_maxdiff,step_exact=step_exact,tokens_disabled=[a[i['id']]['tokens'] for i in items],tokens_enabled=[c[i['id']]['tokens'] for i in items],
           logprob_disabled=[a[i['id']]['logprob'] for i in items],logprob_enabled=[c[i['id']]['logprob'] for i in items],
           logprob_max=max(lp),entropy_min=min(ent),stop_prob_min=min(st),stop_prob_max=max(st),greedy_logprob_equal=all(np.allclose(a[i['id']]['logprob'],c[i['id']]['logprob'],atol=1e-5) for i in items),
           checked_at=time.time(),session=TASK['session'],tpu=os.environ.get('TPU_NAME'),behavior_sampling_sha256=sha(R/'behavior_sampling.py'),manifest_hash=MH)
   atomic(R/'patch-verification.json',pv);print('PATCH_VERIFICATION '+json.dumps(pv),flush=True)
   if run:run.summary['patch_identical_greedy_tokens']=same
   # Pass: patch-on tokens equal patch-off tokens (fresh state each) and the per-step check is exact.
   assert same and step_exact and pv['entropy_min']>=-1e-3 and -1e-5<=pv['stop_prob_min'] and pv['stop_prob_max']<=1+1e-5 and pv['logprob_max']<=1e-5,('PATCH VERIFICATION FAILED',pv)
   verified=True
  status('EVALUATING',dataset=key,completed=total_done,batch_start=start,lease=job['lease'])
  t0=time.time();items=make_items(key,qs,range(SAMPLES));res=runner.run(items,mode='weighted',stats_on=True);elapsed=time.time()-t0
  memory['after_shard']=hbm();atomic(R/'memory.json',memory);headroom_exceeded=False
  if not headroom_checked:
   frac=memory['after_shard']['peak_bytes_in_use']/memory['after_shard']['bytes_limit'];memory['peak_fraction_first_shard']=frac;atomic(R/'memory.json',memory);headroom_checked=True
   print(f'HBM_PEAK_FRACTION={frac:.3f} peak={memory["after_shard"]["peak_bytes_in_use"]} limit={memory["after_shard"]["bytes_limit"]} decode_batch={runner.batch}',flush=True)
   headroom_exceeded=frac>float(TASK.get('hbm_headroom',0.85))
  rs=[];arrays=dict(token_ids=[],logprob=[],entropy=[],stop_prob=[]);offsets=[0];all_lp=[];all_ent=[]
  for it in items:
   q,s=(int(x) for x in it['id'].split(':'));o=res[it['id']];raw=o['tokens']
   end=next((i for i,x in enumerate(raw) if x in stops),len(raw));reason='stop' if end<len(raw) else 'length'
   assert 0<len(raw)<=NEW
   comp=raw[:end];lp=np.asarray(o['logprob'][:end],np.float32);en=np.asarray(o['entropy'][:end],np.float32);sp=np.asarray(o['stop_prob'][:end],np.float32)
   allv=np.asarray(o['logprob']+o['entropy']+o['stop_prob'],np.float64);assert np.isfinite(allv).all()
   assert (np.asarray(o['entropy'])>=-1e-3).all() and (np.asarray(o['stop_prob'])>=-1e-5).all() and (np.asarray(o['stop_prob'])<=1+1e-5).all() and (np.asarray(o['logprob'])<=1e-5).all(),('per-token range check failed',it['id'])
   all_lp+=o['logprob'];all_ent+=o['entropy']
   text=tok.decode(comp,skip_special_tokens=True)
   if BASE[key]=='gsm8k':pred=numeric(text);gold=numeric(rows[q]['answer']);assert gold is not None;correct=pred is not None and Decimal(pred)==Decimal(gold)
   else:
    scored=text
    if VARIANT[key]!='standard':
     _tags=re.findall(r'<answer>(.*?)</answer>',text,flags=re.S);scored=('$\\boxed{'+_tags[-1].strip()+'}$') if _tags else text
    gold='$\\boxed{'+rows[q]['answer']+'}$';pred=request(dict(op='parse',text=scored));correct=bool(pred) and request(dict(op='verify',gold=gold,pred=scored))
   terminal=dict(token=raw[end],logprob=o['logprob'][end],entropy=o['entropy'][end],stop_prob=o['stop_prob'][end]) if reason=='stop' else None
   arrays['token_ids'].append(np.asarray(comp,np.int32));arrays['logprob'].append(lp);arrays['entropy'].append(en.astype(np.float16));arrays['stop_prob'].append(sp.astype(np.float16));offsets.append(offsets[-1]+len(comp))
   rs.append(dict(index=q,subset_position=idx.index(q),sample=s,seed=s,uid=it['uid'],generated_text=text,generated_tokens=len(comp),finish_reason=reason,predicted=pred,correct=bool(correct),extraction_failure=pred is None,terminal=terminal,mean_entropy=float(en.mean()) if len(en) else None,mean_logprob=float(lp.mean()) if len(lp) else None,max_stop_prob=float(sp.max()) if len(sp) else None,protocol_hash=protocol['protocol_hash']))
  # Sampling sanity: under exact sampling from p at T=1, E[-log p(x_t)] = E[H_t]; greedy would make -log p much smaller than H.
  nl=-np.asarray(all_lp);he=np.asarray(all_ent);d=nl-he;sanity=dict(tokens=int(len(d)),mean_neg_logprob=float(nl.mean()),mean_entropy=float(he.mean()),diff=float(d.mean()),diff_se=float(d.std()/max(1,len(d))**0.5))
  questions=[dict(index=q,question=rows[q]['question'],reference=rows[q]['answer'],prompt=prompts[q],prompt_tokens=len(ids[q])) for q in qs]
  if IS_COORDINATOR:
   meta=dict(experiment=E,lease=job['lease'],checkpoint_label=CK,dataset=key,start=start,size=size,rows=rs,questions=questions,protocol=protocol,sampling_sanity=sanity,elapsed_seconds=elapsed,wandb_url=wandb_url,completed_at=time.time(),
             arrays_note='per-sample arrays aligned with completion_token_ids (stop token excluded; see rows[].terminal); slice k = [offsets[k], offsets[k+1]) in rows order')
   buf=io.BytesIO();np.savez_compressed(buf,meta_json=np.frombuffer(json.dumps(meta,ensure_ascii=False).encode(),np.uint8),offsets=np.asarray(offsets,np.int64),
     token_ids=np.concatenate(arrays['token_ids']) if offsets[-1] else np.zeros(0,np.int32),logprob=np.concatenate(arrays['logprob']) if offsets[-1] else np.zeros(0,np.float32),
     entropy=np.concatenate(arrays['entropy']) if offsets[-1] else np.zeros(0,np.float16),stop_prob=np.concatenate(arrays['stop_prob']) if offsets[-1] else np.zeros(0,np.float16))
   f=out/f'q{start:03d}-{job["lease"]}.npz';f.write_bytes(buf.getvalue());digest=sha(f)
   name=f"afterpretraining/evaluations/{E}/{MH[:16]}/shards/{CK}/{key}/q{start:03d}/{job['lease']}-{digest}.npz"
   blob=b.blob(name);blob.upload_from_filename(str(f),if_generation_match=0,checksum='crc32c',timeout=300);blob.reload()
   summ=[dict(index=r['index'],sample=r['sample'],correct=r['correct'],finish_reason=r['finish_reason'],generated_tokens=r['generated_tokens'],extraction_failure=r['extraction_failure'],predicted=r['predicted'],mean_entropy=r['mean_entropy'],max_stop_prob=r['max_stop_prob']) for r in rs]
   ref=dict(lease=job['lease'],checkpoint_label=CK,dataset=key,start=start,size=size,uri='gs://'+b.name+'/'+name,bucket=b.name,object=name,bucket_region='us-east5',generation=int(blob.generation),bytes=int(blob.size),sha256=digest,
            manifest_hash=MH,protocol_hash=protocol['protocol_hash'],completed_at=time.time(),indexes=list(qs),rows_count=len(rs),samples_per_question=SAMPLES,correct=sum(r['correct'] for r in rs),truncated=sum(r['finish_reason']=='length' for r in rs),
            extraction_failures=sum(r['extraction_failure'] for r in rs),tokens=int(offsets[-1]),sampling_sanity=sanity,elapsed_seconds=elapsed,memory=memory,decode_batch=runner.batch,per_device_batch_size=TASK['per_device_batch_size'],rows_summary=summ,wandb_url=wandb_url,max_new_tokens=NEW,stop_token_ids=stops,temperature=TEMPERATURE)
   atomic(R/'result-ref.json',ref)
  total_done+=len(qs);seen.add(job['lease'])
  correct=sum(r['correct'] for r in rs)
  if run:run.log({key+'/shard_correct_samples':correct,key+'/shard_samples':len(rs),key+'/shard_start':start,key+'/mean_entropy':sanity['mean_entropy'],key+'/mean_neg_logprob':sanity['mean_neg_logprob'],key+'/sanity_diff':sanity['diff'],'completed_questions':total_done,'shard_seconds':elapsed,'shard_tokens':int(offsets[-1])})
  status('SHARD_COMPLETE',dataset=key,completed=total_done,batch_start=start,lease=job['lease'])
  print(f'EVAL_PROGRESS ckpt={CK} dataset={key} completed_questions={total_done} start={start} correct_samples={correct}/{len(rs)} tokens={offsets[-1]} seconds={elapsed:.0f} sanity_diff={sanity["diff"]:.4f}+-{sanity["diff_se"]:.4f} process={PROCESS_INDEX}',flush=True)
  while assignment.exists() and json.loads(assignment.read_text())['lease']==job['lease']:time.sleep(1)
  if headroom_exceeded:raise RuntimeError(f'HBM_HEADROOM_EXCEEDED peak fraction {memory["peak_fraction_first_shard"]:.3f} > {TASK.get("hbm_headroom",0.85)} at decode batch {runner.batch}; shard kept, relaunch one per-device-batch step lower')
if __name__=='__main__':main()
