"""Gemma 4 26B-A4B base: DeepScaleR benchmark suite (AIME 2024, AMC 2023, MATH-500, Minerva, OlympiadBench), 16 samples per problem.

Generation only; the controller grades with the pinned DeepScaleR grader (score.py). Cloned from
gemma4-sft80-rlvr-step153-eval-20261004/worker.py (same MaxText OfflineEngine rev, cache-fix attention, multi-host scheduling fix).
"""
import hashlib,json,os,sys,time,subprocess
from pathlib import Path
R=Path(__file__).parent
RT=Path('/home/rebecca/gemma4-cot6144-eval-runtime')
TASK=json.loads((R/'task.json').read_text())
CKPT=TASK['checkpoint']
REV='cc79eb8b0172849875f9dd767946113dc9c40d28'
NEW=6144;PREFILL=2048
SAMPLES=16;TEMPERATURE=0.6;TOP_P=0.95;SEED=0
INSTRUCTION="Let's think step by step and output the final answer within \\boxed{}."
DATASETS=['aime','amc','math','minerva','olympiad_bench']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def atomic(p,v):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n');t.replace(p)

def completion(raw,prompt,stops):
 if raw[:len(prompt)]!=prompt:raise ValueError('Generated tokens do not contain the expected prompt prefix')
 tokens=raw[len(prompt):]
 if not 0<len(tokens)<=NEW:raise ValueError('Invalid completion length')
 end=next((i for i,x in enumerate(tokens) if x in stops),len(tokens))
 return tokens[:end],('stop' if end<len(tokens) else 'length')

def main():
 import jax,numpy as np,wandb,importlib.metadata
 from transformers import AutoTokenizer
 from google.cloud import storage
 sys.path.insert(0,str(RT/'maxtext/src'))
 PROCESS_INDEX=jax.process_index();PROCESS_COUNT=jax.process_count();DEVICE_COUNT=jax.device_count();LOCAL_DEVICE_COUNT=jax.local_device_count()
 assert PROCESS_COUNT==int(TASK['process_count']) and DEVICE_COUNT==int(TASK['device_count']) and LOCAL_DEVICE_COUNT==int(TASK['local_device_count']),(PROCESS_INDEX,PROCESS_COUNT,DEVICE_COUNT,LOCAL_DEVICE_COUNT)
 IS_COORDINATOR=(PROCESS_INDEX==0)
 from maxtext import pyconfig
 from maxtext.inference.offline_engine import OfflineEngine,InputData
 from maxtext.inference import offline_engine as _oe
 from maxtext.inference import inference_utils as _iu
 # Multi-host determinism (2026-10-03, from the step-153 eval): drain detokenization synchronously before every scheduling
 # decision so all hosts dispatch identical programs.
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
 # Sampling RNG: upstream OfflineEngine passes one fixed key to every prefill and every decode step, so the 16 copies of a prompt
 # would share their first token and every step would reuse the same noise. Advance the key per call instead:
 # key = fold_in(job key, counter), job key = fold_in(fold_in(PRNGKey(SEED), dataset), first problem). Scheduling is synchronous
 # and identical on all hosts, so every host derives the same keys.
 RNG=dict(key=None,n=0)
 def next_key():
  k=jax.random.fold_in(RNG['key'],RNG['n']);RNG['n']+=1;return k
 _prefill_process=_oe.PrefillHelper.process
 def _process(self,*args,**kwargs):
  self.rng=next_key();return _prefill_process(self,*args,**kwargs)
 _oe.PrefillHelper.process=_process
 def _decode(self):
  for i in range(self.min_decode_steps):
   self.decode_state,result_tokens,log_prob=self._jitted_generate_fn(self.params,self.decode_state,next_key())
   if i==self.min_decode_steps-1:jax.block_until_ready(result_tokens)
   self.detokenization_queue.put_nowait(_oe.DetokenizationTask(task_type='decode',tokens_buffer=result_tokens,logprob_buffer=log_prob))
 _oe.InferenceWorker.decode=_decode
 # vLLM order (DeepScaleR's sampler): temperature first, then the top-p nucleus. Upstream MaxText computes the nucleus on
 # untempered logits and divides by the temperature afterwards.
 _sampling=_iu.sampling
 def _vllm_order_sampling(logits,rng,algorithm,topk=0,nucleus_topp=0,temperature=1.0):
  if algorithm=='nucleus':return _iu.sample_nucleus_topp_logits(logits/temperature,nucleus_topp,1.0,rng)
  return _sampling(logits,rng,algorithm,topk=topk,nucleus_topp=nucleus_topp,temperature=temperature)
 _iu.sampling=_vllm_order_sampling
 actual_revision=subprocess.check_output(['git','-C',str(RT/'maxtext'),'rev-parse','HEAD'],text=True).strip() if (RT/'maxtext/.git').exists() else (RT/'maxtext/.source-revision').read_text().strip()
 assert actual_revision==REV
 # Region-local results bucket only (asia-northeast1 or europe-west4); the bucket's location is checked before any write.
 region=TASK['region'];bucket={'asia-northeast1':'rebecca_asia_northeast1','europe-west4':'rebecca_europe_west4'}[region];assert TASK['bucket']==bucket and CKPT.startswith('gs://'+bucket+'/')
 b=storage.Client().bucket(bucket);b.reload(timeout=30);assert b.location.upper()==region.upper()
 tok=AutoTokenizer.from_pretrained(R/'tokenizer',local_files_only=True);tok.chat_template=(R/'chat_template.jinja').read_text()
 # User 2026-10-05: also stop at <|turn> (105). Gemma 4 base skips <turn|> and opens a new invented user turn after its answer;
 # the smoke shard showed the grader then read \boxed{} from invented turns. SFT/RL models emit <turn|> first, so they are unaffected.
 stops=sorted(set([int(tok.eos_token_id),int(tok.convert_tokens_to_ids('<|turn>')),int(tok.convert_tokens_to_ids('<turn|>'))]));assert stops==[1,105,106]
 overrides=['model_name=gemma4-26b','use_multimodal=false','scan_layers=false',f"tokenizer_path={R/'tokenizer'}",f'load_parameters_path={CKPT}','attention=dot_product','sparse_matmul=true','megablox=true','dtype=bfloat16','weight_dtype=bfloat16',f"ici_fsdp_parallelism={int(TASK['ici_fsdp_parallelism'])}",f"ici_expert_parallelism={int(TASK['ici_expert_parallelism'])}",f"ici_tensor_parallelism={int(TASK['ici_tensor_parallelism'])}",'allow_split_physical_axes=true','num_vocab_tiling=16',f"per_device_batch_size={TASK['per_device_batch_size']}",'skip_jax_distributed_system=true',f'max_prefill_predict_length={PREFILL}',f'max_target_length={PREFILL+NEW}','decode_sampling_strategy=nucleus',f'decode_sampling_nucleus_p={TOP_P}',f'decode_sampling_temperature={TEMPERATURE}','decode_sampling_top_k=0','return_log_prob=true','async_checkpointing=false','quantize_kvcache=false','checkpoint_storage_use_ocdbt=false','checkpoint_storage_use_zarr3=false']
 sources=json.loads((R/'source.json').read_text());specs={}
 for key in DATASETS:
  rows=json.loads((R/(key+'.json')).read_text());assert sha(R/(key+'.json'))==sources[key]['normalized_sha256']
  prompts=[tok.apply_chat_template([dict(role='user',content=f"{x['problem']} {INSTRUCTION}")],tokenize=False,add_generation_prompt=True) for x in rows]
  ids=tok(prompts,add_special_tokens=False)['input_ids'];assert max(map(len,ids))<=PREFILL,(key,max(map(len,ids)))
  protocol=dict(experiment=TASK['experiment'],model='google/gemma-4-26B-A4B',model_revision='24548b62aa021d562695c04aaf7758a1ea47990b',checkpoint=CKPT,checkpoint_step=0,checkpoint_provenance=json.loads((R/'checkpoint-source.json').read_text()),dataset=sources[key],dataset_key=key,shots=0,samples_per_problem=SAMPLES,seed=SEED,rng='fold_in(fold_in(fold_in(PRNGKey(seed),dataset_index),job_first_problem),call_counter) per prefill/decode call',instruction=INSTRUCTION,prompt_format='{problem} {instruction} as the sole user turn (DeepScaleR scripts/data/deepscaler_dataset.py)',chat_template='saved Gemma training chat template (same as all Gemma 4 evals); no system message',thinking_mode='off: no <|think|> token, no thinking prefix',prompt_hash=canonical(prompts),template_sha256=sha(R/'chat_template.jinja'),tokenizer_sha256=sha(R/'tokenizer/tokenizer.json'),max_new_tokens=NEW,max_prefill_tokens=PREFILL,max_context=PREFILL+NEW,decoding='nucleus sampling, temperature then top-p (vLLM order)',temperature=TEMPERATURE,top_p=TOP_P,top_k=None,stop_token_ids=stops,stop_strings=[],deepscaler_reference=dict(samples=16,temperature=0.6,top_p=0.95,max_response_tokens=32768,deviation='max_new_tokens 6144 (user choice 2026-10-05), comparable with the other Gemma 4 evals'),metric='pass@1 averaged over 16 samples (mean correct/total samples)',extraction='DeepScaleR grader: last \\boxed{}, grade_answer_mathd or grade_answer_sympy; no </think> gate (labeled deviation)',maxtext_revision=REV,attention_sha256=sha(RT/'maxtext/src/maxtext/layers/attentions.py'),attention_op_sha256=sha(RT/'maxtext/src/maxtext/layers/attention_op.py'),engine_sha256=sha(RT/'maxtext/src/maxtext/inference/offline_engine.py'),maxengine_sha256=sha(RT/'maxtext/src/maxtext/inference/maxengine/maxengine.py'),evaluator_sha256=sha(__file__),precision='bfloat16 weights/compute/KV',topology=dict(type=TASK['accelerator'],workers=PROCESS_COUNT,devices=DEVICE_COUNT,local_devices=LOCAL_DEVICE_COUNT,fsdp=int(TASK['ici_fsdp_parallelism']),ep=int(TASK['ici_expert_parallelism']),tp=int(TASK['ici_tensor_parallelism']),decode_batch=int(float(TASK['per_device_batch_size'])*DEVICE_COUNT)),overrides=overrides,versions={n:importlib.metadata.version(n) for n in ['jax','jaxlib','flax','orbax-checkpoint','transformers','google-jetstream']})
  protocol['protocol_hash']=canonical(protocol);out=R/key;out.mkdir(exist_ok=True)
  atomic(out/'protocol.json',protocol);atomic(out/'prompt-preview.json',dict(prompt=prompts[0],tokens=len(ids[0]),stops=stops))
  specs[key]=(rows,prompts,ids,protocol)
 run=wandb.init(entity='yec01764',project='gemma4-deepscaler-eval',id=TASK['wandb_id'],name=TASK['wandb_id'],resume='allow',allow_val_change=True,config=dict(protocols={k:v[3] for k,v in specs.items()},protocol_hashes={k:v[3]['protocol_hash'] for k,v in specs.items()},task=TASK)) if IS_COORDINATOR else None
 wandb_url=run.url if run else ''
 if IS_COORDINATOR:atomic(R/'wandb.json',dict(url=run.url,id=run.id));print('WANDB_URL='+run.url,flush=True)
 def status(phase,**kw):atomic(R/'progress.json',dict(phase=phase,updated_at=time.time(),wandb_url=wandb_url,process_index=PROCESS_INDEX,process_count=PROCESS_COUNT,**kw))
 status('LOADING_CHECKPOINT',completed=0)
 cfg=pyconfig.initialize(['evaluate.py',str(RT/'maxtext/src/maxtext/configs/base.yml'),*overrides])
 atomic(R/'resolved-config.json',json.loads(json.dumps((cfg.model_dump() if hasattr(cfg,'model_dump') else cfg.get_keys()),default=str)))
 assert cfg.decode_sampling_strategy=='nucleus' and float(cfg.decode_sampling_temperature)==TEMPERATURE and float(cfg.decode_sampling_nucleus_p)==TOP_P
 RNG['key']=jax.random.PRNGKey(SEED)
 engine=OfflineEngine(cfg,enable_batch_prefill=False,tokenizer=tok,eos_ids=stops);assert engine.max_decode_length==NEW
 total_done=0;seen=set()
 while True:
  status('WAITING_FOR_SHARD',completed=total_done)
  assignment=R/'assignment.json'
  while not assignment.exists():
   if (R/'drain').exists():
    status('DRAINED',completed=total_done)
    if run:run.finish()
    return
   time.sleep(1)
  job=json.loads(assignment.read_text())
  if job['lease'] in seen:time.sleep(1);continue
  key=job['dataset'];start=int(job['start']);size=int(job['size']);rows,prompts,ids,protocol=specs[key]
  indexes=list(range(start,min(start+size,len(rows))));assert indexes
  status('EVALUATING',dataset=key,completed=total_done,batch_start=start,lease=job['lease'])
  RNG['key']=jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(SEED),DATASETS.index(key)),start);RNG['n']=0
  inputs=[InputData(id=f'{i}:{s}',tokens=np.asarray(ids[i],dtype=np.int32),true_length=len(ids[i])) for i in indexes for s in range(SAMPLES)]
  t0=time.time();outputs=engine.batch_inference(inputs,desc=f'{key} {start}');by={str(o.index):o for o in outputs};assert set(by)=={x.id for x in inputs}
  rs=[]
  for i in indexes:
   for s in range(SAMPLES):
    o=by[f'{i}:{s}'];assert o.prompt_length==len(ids[i]);tokens,reason=completion([int(x) for x in o.token_ids],ids[i],stops)
    rs.append(dict(index=i,sample=s,generated_text=tok.decode(tokens,skip_special_tokens=True),generated_tokens=len(tokens),finish_reason=reason,first_token=int(tokens[0]),protocol_hash=protocol['protocol_hash']))
  elapsed=time.time()-t0;total_done+=len(rs);seen.add(job['lease'])
  distinct_first=len({(r['index'],r['first_token']) for r in rs})
  if run:run.log({key+'/shard_sequences':len(rs),key+'/shard_truncated':sum(r['finish_reason']=='length' for r in rs),key+'/shard_seconds':elapsed,key+'/shard_generated_tokens':sum(r['generated_tokens'] for r in rs),'completed_sequences':total_done,'distinct_first_tokens_per_problem':distinct_first/len(indexes)})
  if IS_COORDINATOR:
   result=dict(lease=job['lease'],dataset=key,start=start,size=size,rows=rs,protocol=protocol,task=TASK,wandb_url=wandb_url,elapsed_seconds=elapsed,completed_at=time.time())
   atomic(R/'result.json',result);digest=sha(R/'result.json')
   name=f"afterpretraining/evaluations/{TASK['experiment']}/shards/{key}/batch-{start:04d}/{job['lease']}-{digest}.json"
   blob=b.blob(name);blob.upload_from_filename(str(R/'result.json'),if_generation_match=0,checksum='crc32c',timeout=180);blob.reload()
   atomic(R/'result-ref.json',dict(lease=job['lease'],dataset=key,start=start,uri=f'gs://{b.name}/{name}',bucket_region=region,generation=int(blob.generation),bytes=int(blob.size),sha256=digest,protocol_hash=protocol['protocol_hash']))
  status('SHARD_COMPLETE',dataset=key,completed=total_done,batch_start=start,lease=job['lease'])
  print(f'EVAL_PROGRESS dataset={key} start={start} sequences={len(rs)} seconds={elapsed:.0f} completed={total_done} process={PROCESS_INDEX}',flush=True)
  # Controller acknowledges collection before this worker accepts another lease.
  while assignment.exists() and json.loads(assignment.read_text())['lease']==job['lease']:time.sleep(1)
if __name__=='__main__':main()
