"""Teacher-forced scoring worker for gemma4-behavior-scoring-east5-20261016.

Scores existing T=1 behavior samples (gemma4-behavior-sampling-east5-20261009) under one checkpoint: for every sample,
sequence = the sample's exact prompt + its completion tokens + its stop token (when it stopped), and this worker returns
log P_scorer(token_t | tokens_<t) for every completion token, via the upstream MaxEngine prefill with return_prompt_logp=True
(no new generation, no model changes). Outputs per-token log-probs aligned with the sample's tokens.
"""
import hashlib,io,json,os,sys,time,subprocess
from pathlib import Path
R=Path(__file__).parent
RT=Path('/home/rebecca/gemma4-cot6144-eval-runtime')
TASK=json.loads((R/'task.json').read_text())
CK=TASK['checkpoint_label'];CKPT=TASK['checkpoint']
E='gemma4-behavior-scoring-east5-20261016'
REV='cc79eb8b0172849875f9dd767946113dc9c40d28'
PREFILL=8192;SAMPLES=8   # max_target_length=PREFILL+32: per_device_batch_size 0.5 x length must divide by num_vocab_tiling=16
# v3 (2026-10-16): finer buckets (69% -> ~85% real positions) and pipelined dispatch (up to PIPELINE prefills queued on the device
# before the oldest result is fetched; results are read in order, so outputs are the same as one-at-a-time scoring).
BUCKETS=[1024,1536,2048,3072,4096,6144,8192]   # padded lengths (one compile each; all multiples of 512)
PIPELINE=4
SAMPLING_MANIFEST='2652159335edb57dec2ce0459e4d8d830dd2c72c166d81da88f05f068803d43e'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def atomic(p,v):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n');t.replace(p)

def main():
 manifest=json.loads((R/'protocol-manifest.json').read_text());MH=canonical(manifest)
 assert MH==TASK['manifest_hash'],('protocol manifest hash mismatch',MH,TASK['manifest_hash'])
 assert sha(R/'evaluate.py')==manifest['code']['score_worker_sha256'] and sha(R/'subset.json')==manifest['rollouts']['subset_sha256']
 assert sha(R/'rollouts.json')==manifest['rollouts']['rollouts_index_sha256']
 rollouts=json.loads((R/'rollouts.json').read_text());subset=json.loads((R/'subset.json').read_text())
 import jax,jax.numpy as jnp,numpy as np,wandb,importlib.metadata
 from transformers import AutoTokenizer
 from google.cloud import storage
 sys.path.insert(0,str(RT/'maxtext/src'))
 PROCESS_INDEX=jax.process_index();PROCESS_COUNT=jax.process_count();DEVICE_COUNT=jax.device_count();LOCAL_DEVICE_COUNT=jax.local_device_count()
 assert PROCESS_COUNT==int(TASK['process_count']) and DEVICE_COUNT==int(TASK['device_count']) and LOCAL_DEVICE_COUNT==int(TASK['local_device_count'])
 IS_COORDINATOR=(PROCESS_INDEX==0)
 from maxtext import pyconfig
 from maxtext.inference.offline_engine import OfflineEngine
 actual_revision=(RT/'maxtext/.source-revision').read_text().strip() if not (RT/'maxtext/.git').exists() else subprocess.check_output(['git','-C',str(RT/'maxtext'),'rev-parse','HEAD'],text=True).strip()
 assert actual_revision==REV
 for path,k in [('layers/attentions.py','attention_sha256'),('layers/attention_op.py','attention_op_sha256'),('inference/offline_engine.py','engine_sha256'),('inference/maxengine/maxengine.py','maxengine_sha256'),('inference/inference_utils.py','inference_utils_sha256')]:
  assert sha(RT/'maxtext/src/maxtext'/path)==manifest['code'][k],path
 assert TASK['region']=='us-east5'
 b=storage.Client().bucket('rebecca_east5');b.reload(timeout=30);assert b.location.upper()=='US-EAST5'
 tok=AutoTokenizer.from_pretrained(R/'tokenizer',local_files_only=True)
 stops=sorted(set([int(tok.eos_token_id),int(tok.convert_tokens_to_ids('<turn|>'))]));assert stops==[1,106]
 overrides=['model_name=gemma4-26b','use_multimodal=false','scan_layers=false','tokenizer_path=/home/rebecca/gemma4-cot6144-eval-20260919/tokenizer',f'load_parameters_path={CKPT}','attention=dot_product','sparse_matmul=true','megablox=true','dtype=bfloat16','weight_dtype=bfloat16',
            f"ici_fsdp_parallelism={int(TASK['ici_fsdp_parallelism'])}",f"ici_expert_parallelism={int(TASK['ici_expert_parallelism'])}",f"ici_tensor_parallelism={int(TASK['ici_tensor_parallelism'])}",'allow_split_physical_axes=true','num_vocab_tiling=16',
            f"per_device_batch_size={TASK['per_device_batch_size']}",'skip_jax_distributed_system=true',f'max_prefill_predict_length={PREFILL}',f'max_target_length={PREFILL+32}','decode_sampling_strategy=greedy','return_log_prob=true','async_checkpointing=false','quantize_kvcache=false']+list(TASK.get('restore_overrides') or [])
 run=wandb.init(entity='yec01764',project='gemma4-behavior-scoring',id=TASK['wandb_id'],name=TASK['wandb_id'],resume='allow',allow_val_change=True,
                config=dict(manifest_hash=MH,scorer=CK,checkpoint=CKPT,accelerator=TASK['accelerator'],sampling_manifest=SAMPLING_MANIFEST)) if IS_COORDINATOR else None
 if run:run.summary['manifest_hash']=MH
 wandb_url=run.url if run else ''
 if IS_COORDINATOR and run:atomic(R/'wandb.json',dict(url=run.url,id=run.id));print('WANDB_URL='+run.url,flush=True)
 def status(phase,**kw):atomic(R/'progress.json',dict(phase=phase,updated_at=time.time(),scorer=CK,wandb_url=wandb_url,process_index=PROCESS_INDEX,process_count=PROCESS_COUNT,manifest_hash=MH,**kw))
 status('LOADING_CHECKPOINT',completed=0)
 if TASK.get('checkpoint_tree_prefix'):
  # GRPO actor checkpoints nest the model under the RL wrapper's key ('base'); restore that subtree (as in the sampling run).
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
 engine=OfflineEngine(cfg,enable_batch_prefill=False,tokenizer=tok,eos_ids=stops)
 me=engine.worker.engine;params=engine.worker.params
 def hbm():
  st=[d.memory_stats() or {} for d in jax.local_devices()]
  return dict(bytes_in_use=max(s.get('bytes_in_use',0) for s in st),peak_bytes_in_use=max(s.get('peak_bytes_in_use',0) for s in st),bytes_limit=min(s.get('bytes_limit',0) or 1<<62 for s in st),at=time.time())
 memory=dict(after_init=hbm());print('SCORE_PHASE=CHECKPOINT_LOADED '+json.dumps(memory['after_init']),flush=True)

 # Multi-host slices: replicate the per-token output before fetching it (same reason as the sampling runner's _replicated).
 replicate=jax.jit(lambda x:x,out_shardings=me.replicated_sharding)
 def dispatch(ids):
  """Queue one teacher-forced prefill (asynchronous); returns (true length, device array of per-token log-probs)."""
  n=len(ids);L=next(x for x in BUCKETS if x>=n)
  padded=np.zeros(L,np.int32);padded[:n]=ids
  prefix,_=me.prefill(params=params,padded_tokens=jnp.asarray(padded),true_length=n,return_prompt_logp=True)
  return n,replicate(prefix['prompt_logp'])   # only the log-probs are kept; the prefill's KV cache is released
 def score_many(seqs):
  """log P(ids[t] | ids[:t]) for every sequence, with up to PIPELINE prefills in flight; results in input order."""
  import collections
  out=[None]*len(seqs);inflight=collections.deque()
  def drain_one():
   j,n,arr=inflight.popleft();out[j]=np.asarray(jax.device_get(arr))[0,:n].astype(np.float64)
  for i,ids in enumerate(seqs):
   inflight.append((i,)+dispatch(ids))
   if len(inflight)>=PIPELINE:drain_one()
  while inflight:drain_one()
  return out   # out[k][0] is NaN (no context); out[k][t] scores seqs[k][t]
 def score(ids):return score_many([ids])[0]
 status('COMPILING',completed=0)
 t0=time.time()
 for L in BUCKETS:   # compile every bucket up front and see the peak HBM before any real work
  score(list(range(2,2+L)))
 memory['after_warmup']=hbm();atomic(R/'memory.json',memory)
 print(f'SCORE_PHASE=WARM buckets={BUCKETS} seconds={time.time()-t0:.0f} HBM={json.dumps(memory["after_warmup"])}',flush=True)

 cache={}
 def shard(set_key,ref):
  """Behavior-sampling shard (exact object + generation, sha256-checked), cached on local disk."""
  f=R/'rollouts'/set_key/f"{ref['sha256']}.npz"
  if not f.exists():
   f.parent.mkdir(parents=True,exist_ok=True)
   data=b.blob(ref['object'],generation=int(ref['generation'])).download_as_bytes(raw_download=True)
   assert hashlib.sha256(data).hexdigest()==ref['sha256'],ref['object'];tmp=Path(str(f)+'.tmp');tmp.write_bytes(data);tmp.replace(f)
  if f not in cache:
   z=np.load(f);meta=json.loads(bytes(z['meta_json']).decode())
   assert meta['protocol']['manifest_hash']==SAMPLING_MANIFEST and meta['experiment']=='gemma4-behavior-sampling-east5-20261009'
   cache[f]=(z,meta)
  return cache[f]
 def samples_for(set_key,q):
  """The 8 samples of question q in set_key: (row, prompt_ids, completion_ids incl. stop token, saved_logp incl. stop token)."""
  gen,key=set_key.split('.');ref=next(r for r in rollouts[set_key] if q in r['indexes'])
  z,meta=shard(set_key,ref);assert meta['checkpoint_label']==gen and meta['dataset']==key
  qmeta=next(x for x in meta['questions'] if int(x['index'])==q)
  pids=tok(qmeta['prompt'],add_special_tokens=False)['input_ids'];assert len(pids)==int(qmeta['prompt_tokens']),(set_key,q,len(pids),qmeta['prompt_tokens'])
  off=z['offsets'];out=[]
  for k,row in enumerate(meta['rows']):
   if int(row['index'])!=q:continue
   comp=[int(x) for x in z['token_ids'][off[k]:off[k+1]]];saved=[float(x) for x in z['logprob'][off[k]:off[k+1]]]
   if row.get('terminal'):comp.append(int(row['terminal']['token']));saved.append(float(row['terminal']['logprob']))
   out.append((row,pids,comp,saved))
  assert len(out)==SAMPLES and sorted(int(r['sample']) for r,_,_,_ in out)==list(range(SAMPLES)),(set_key,q)
  return sorted(out,key=lambda x:int(x[0]['sample']))
 def score_questions(set_key,qs):
  """All samples of the given questions, scored as one pipelined stream."""
  items=[(q,)+s for q in qs for s in samples_for(set_key,q)]
  lps=score_many([pids+comp for _,_,pids,comp,_ in items]);rows=[]
  for (q,row,pids,comp,saved),full in zip(items,lps):
   lp=full[len(pids):];assert len(lp)==len(comp) and np.isfinite(lp).all() and (lp<=1e-4).all(),(set_key,q,row['sample'])
   rows.append(dict(index=q,sample=int(row['sample']),generator=set_key.split('.')[0],prompt_tokens=len(pids),tokens=len(comp),stopped=bool(row.get('terminal')),
                    finish_reason=row['finish_reason'],correct=bool(row['correct']),sum_logp=float(lp.sum()),sum_logp_generator=float(np.sum(saved)),lp=lp.astype(np.float32),saved=np.asarray(saved,np.float32)))
  return rows
 def score_question(set_key,q):return score_questions(set_key,[q])

 # Self-check (first launch of each scorer): scoring the scorer's OWN samples must reproduce the log-probs saved while sampling
 # (same weights; prefill vs incremental decode differ only by bf16 numerics).
 if TASK.get('self_check') and not (R/'scoring-check.json').exists():
  status('SELF_CHECK',completed=0)
  own=next(s for s in TASK['sets'] if s.split('.')[0]==CK);q=subset[own.split('.')[1].replace('_rl','')]['indices'][0]
  rs=score_question(own,q);d=np.concatenate([r['lp']-r['saved'] for r in rs]).astype(np.float64)
  corr=float(np.corrcoef(np.concatenate([r['lp'] for r in rs]),np.concatenate([r['saved'] for r in rs]))[0,1])
  chk=dict(scorer=CK,set=own,question=q,sequences=len(rs),tokens=int(len(d)),mean_abs_diff=float(np.abs(d).mean()),p99_abs_diff=float(np.percentile(np.abs(d),99)),max_abs_diff=float(np.abs(d).max()),
           mean_diff=float(d.mean()),corr=corr,sum_logp_rel_diff=float(np.mean([abs(r['sum_logp']-r['sum_logp_generator'])/max(1.0,abs(r['sum_logp_generator'])) for r in rs])),
           passed=bool(np.abs(d).mean()<=0.05 and corr>=0.99),criteria='mean |scored - saved| <= 0.05 nats/token and corr >= 0.99',manifest_hash=MH,session=TASK['session'],checked_at=time.time())
  atomic(R/'scoring-check.json',chk);print('SCORING_CHECK '+json.dumps(chk),flush=True)
  if run:run.summary.update({'self_check/'+k:v for k,v in chk.items() if isinstance(v,(int,float,bool))})
  assert chk['passed'],('SCORING CHECK FAILED',chk)

 total_done=0;seen=set()
 while True:
  status('WAITING_FOR_JOB',completed=total_done)
  assignment=R/'assignment.json'
  while not assignment.exists():
   if (R/'drain').exists():
    status('DRAINED',completed=total_done)
    if run:run.finish()
    return
   time.sleep(1)
  job=json.loads(assignment.read_text())
  if job['lease'] in seen:time.sleep(1);continue
  set_key=job['dataset'];start=int(job['start']);size=int(job['size'])
  assert job['checkpoint_label']==CK and set_key in TASK['sets']
  idx=subset[set_key.split('.')[1].replace('_rl','')]['indices'];qs=idx[start:start+size]
  status('SCORING',set=set_key,completed=total_done,batch_start=start,lease=job['lease'])
  t0=time.time();rows=score_questions(set_key,qs);elapsed=time.time()-t0
  memory['after_job']=hbm();atomic(R/'memory.json',memory)
  offsets=np.cumsum([0]+[r['tokens'] for r in rows]).astype(np.int64)
  ntok=int(offsets[-1]);kl_tok=float(sum(r['sum_logp_generator']-r['sum_logp'] for r in rows)/max(1,ntok))
  if IS_COORDINATOR:
   meta=dict(experiment=E,lease=job['lease'],scorer=CK,set=set_key,start=start,size=size,questions=qs,manifest_hash=MH,sampling_manifest=SAMPLING_MANIFEST,
             rows=[{k:v for k,v in r.items() if k not in ('lp','saved')} for r in rows],elapsed_seconds=elapsed,completed_at=time.time(),wandb_url=wandb_url,
             arrays_note='logp[offsets[k]:offsets[k+1]] = log P_scorer of sample k completion tokens incl. its stop token when it stopped (rows order); saved = the generator log-probs from sampling, same alignment')
   buf=io.BytesIO();np.savez_compressed(buf,meta_json=np.frombuffer(json.dumps(meta,ensure_ascii=False).encode(),np.uint8),offsets=offsets,
     logp=np.concatenate([r['lp'] for r in rows]).astype(np.float32),saved=np.concatenate([r['saved'] for r in rows]).astype(np.float32))
   out=R/'out';out.mkdir(exist_ok=True);f=out/f'{set_key}-q{start:03d}-{job["lease"]}.npz';f.write_bytes(buf.getvalue());digest=sha(f)
   name=f"afterpretraining/evaluations/{E}/{MH[:16]}/scores/{CK}/{set_key}/q{start:03d}/{job['lease']}-{digest}.npz"
   blob=b.blob(name);blob.upload_from_filename(str(f),if_generation_match=0,checksum='crc32c',timeout=300);blob.reload()
   ref=dict(lease=job['lease'],scorer=CK,checkpoint_label=CK,dataset=set_key,set=set_key,start=start,size=size,uri='gs://'+b.name+'/'+name,bucket=b.name,object=name,bucket_region='us-east5',generation=int(blob.generation),bytes=int(blob.size),sha256=digest,
            manifest_hash=MH,completed_at=time.time(),indexes=list(qs),rows_count=len(rows),samples_per_question=SAMPLES,scored_tokens=ntok,
            sum_logp=float(sum(r['sum_logp'] for r in rows)),sum_logp_generator=float(sum(r['sum_logp_generator'] for r in rows)),kl_per_token_estimate=kl_tok,elapsed_seconds=elapsed,memory=memory,wandb_url=wandb_url)
   atomic(R/'result-ref.json',ref)
  total_done+=len(qs);seen.add(job['lease'])
  if run:run.log({'set':set_key,'completed_questions':total_done,'job_seconds':elapsed,'job_tokens':ntok,'tokens_per_second':ntok/max(elapsed,1e-6),set_key+'/kl_per_token_estimate':kl_tok})
  status('JOB_COMPLETE',set=set_key,completed=total_done,batch_start=start,lease=job['lease'])
  print(f'SCORE_PROGRESS scorer={CK} set={set_key} start={start} questions={len(qs)} tokens={ntok} seconds={elapsed:.0f} tok_per_s={ntok/max(elapsed,1e-6):.0f} kl_tok={kl_tok:.4f}',flush=True)
  while assignment.exists() and json.loads(assignment.read_text())['lease']==job['lease']:time.sleep(1)
if __name__=='__main__':main()
