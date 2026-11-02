"""Matched GSM8K evaluation; explicit completion-only decoding and 2048 new tokens."""
import argparse, hashlib, json, os, re, sys, time, tarfile
from decimal import Decimal
from pathlib import Path

ROOT=Path('/home/rebecca/math-autostart-20260915/gemma/worker')
RUNTIME=Path('/home/rebecca/math-autostart-20260915/gemma/runtime')
REV='cc79eb8b0172849875f9dd767946113dc9c40d28'
IDENTITY=json.loads((ROOT/'run-identity.json').read_text())
START=IDENTITY['range_start'];END=IDENTITY['range_end'];WORKER=IDENTITY['worker']
CHECKPOINTS={v:'/home/rebecca/math-autostart-20260915/gemma/memory/native/0/items' for v in ['base','sft']}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def atomic(p,x):
 p=Path(p); tmp=p.with_name(p.name+'.tmp'); tmp.write_text(json.dumps(x,sort_keys=True,indent=2)+'\n'); os.replace(tmp,p)
_scorer=None
class Parsed(str):
 pass
def score_request(payload):
 global _scorer
 import subprocess
 if _scorer is None:
  env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'scoring-deps')
  _scorer=subprocess.Popen([sys.executable,str(ROOT/'scoring_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
 _scorer.stdin.write(json.dumps(payload)+'\n');_scorer.stdin.flush();line=_scorer.stdout.readline()
 if not line:raise RuntimeError('Isolated scorer exited')
 reply=json.loads(line)
 if 'error' in reply:raise RuntimeError(reply['error'])
 return reply['value']
def number(text):
 value=score_request({'op':'parse','text':text})
 if value is None:return None
 p=Parsed(value);p.raw=text;return p
def equivalent(pred,target):
 return bool(pred) and bool(score_request({'op':'verify','gold':target.raw,'pred':pred.raw}))

def prepare(variant):
 from transformers import AutoTokenizer
 rows=json.loads((ROOT/'test.json').read_text()); assert len(rows)==500
 tok=AutoTokenizer.from_pretrained(Path('/home/rebecca/math-autostart-20260915/gemma/memory/hf'),local_files_only=True)
 tok.chat_template=(ROOT/'chat_template.jinja').read_text()
 prompts=tok.apply_chat_template([[{'role':'user','content':r['question']+'\nPlease reason step by step, and put your final answer within \\boxed{}.'}] for r in rows],tokenize=False,add_generation_prompt=True)
 assert all(p.endswith('<|turn>model\n') for p in prompts)
 ids=tok(prompts,add_special_tokens=False)['input_ids']; assert max(map(len,ids))<=2048
 stops=sorted(set([int(tok.eos_token_id),int(tok.convert_tokens_to_ids('<turn|>'))]))
 assert all(tok.convert_ids_to_tokens(i) in ['<turn|>','<eos>'] for i in stops)
 config=[f'model_name=gemma4-26b','use_multimodal=false','scan_layers=false','tokenizer_path=/home/rebecca/math-autostart-20260915/gemma/memory/hf',f'load_parameters_path={CHECKPOINTS[variant]}','attention=dot_product','sparse_matmul=True','megablox=True','dtype=bfloat16','weight_dtype=bfloat16','per_device_batch_size=1','ici_fsdp_parallelism=1','ici_expert_parallelism=4','ici_tensor_parallelism=1','allow_split_physical_axes=true','skip_jax_distributed_system=true','max_prefill_predict_length=2048','max_target_length=4096','decode_sampling_strategy=greedy','return_log_prob=true','async_checkpointing=false','quantize_kvcache=false']
 protocol={'protocol_family':'math500-stratified-zero-shot-chat-new2048-equivalence-v1','model':'google/gemma-4-26B-A4B','base_model_revision':'24548b62aa021d562695c04aaf7758a1ea47990b','variant':variant,'checkpoint_step':0 if variant=='base' else 233,'checkpoint':CHECKPOINTS[variant],'dataset':'EleutherAI/hendrycks_math','dataset_config':'all seven subjects','dataset_revision':'21a5633873b6a120296cce3e2df9d5550074f4a3','split':'test','examples':500,'selection':json.loads((ROOT/'selection.json').read_text()),'dataset_content_sha256':canonical(rows),'num_fewshot':0,'fewshot_seed':None,'prompt':'question + newline + Please reason step by step, and put your final answer within \\boxed{}.; sole user content; no system message','chat_template_sha256':hashlib.sha256(tok.chat_template.encode()).hexdigest(),'prompt_list_sha256':canonical(prompts),'thinking_mode':'no explicit thinking prefix; native Gemma model turn; identical base and SFT','max_new_tokens':2048,'max_prefill_tokens':2048,'max_target_length':4096,'decoding':'greedy','temperature':0.0,'top_p':1.0,'top_k':'not used by greedy argmax','seed':0,'samples_per_problem':1,'stop_token_ids':stops,'stop_strings':[],'score':'Math-Verify LatexExtractionConfig() then ExprExtractionConfig(); no_fallback; first_match; verify(gold,pred); pinned dependency versions in scoring-versions.json','metric':'mathematical_equivalence','scoring_versions':json.loads((ROOT/'scoring-versions.json').read_text()),'backend':'MaxText OfflineEngine','maxtext_revision':REV,'precision':'bfloat16','compute_dtype':'bfloat16','weight_dtype':'bfloat16','quantize_kvcache':False,'kv_cache_dtype':'bfloat16','topology':{'accelerator':'v4-8','workers':1,'devices':4,'worker_index':WORKER,'local_devices':4,'independent_worker_process':True,'fsdp':1,'expert_parallelism':4,'tensor_parallelism':1},'mini_shard_size':4,'decode_slots':4,'resolved_cli_overrides':config,'evaluator_sha256':sha(__file__),'scoring_worker_sha256':sha(ROOT/'scoring_worker.py'),'engine_sha256':sha(RUNTIME/'maxtext/src/maxtext/inference/offline_engine.py'),'maxengine_sha256':sha(RUNTIME/'maxtext/src/maxtext/inference/maxengine/maxengine.py'),'completion_handling':'assert prompt prefix; slice token_ids[prompt_length:]; cut at first EOS/turn terminator; skip special tokens'}
 protocol.update(range_start=START,range_end=END,range_examples=END-START,checkpoint_hf_source=json.loads((ROOT/'download-ready.json').read_text()))
 import importlib.metadata,platform
 protocol['runtime_versions']={n:importlib.metadata.version(n) for n in ['jax','jaxlib','libtpu','flax','orbax-checkpoint','tensorstore','transformers','torch','numpy','omegaconf','huggingface-hub','wandb','google-jetstream']}
 protocol['python_version']=platform.python_version()
 protocol['kvcache_source_sha256']=sha(RUNTIME/'maxtext/src/maxtext/inference/kvcache.py')
 protocol['protocol_hash']=canonical(protocol)
 out=ROOT/('gemma-'+variant+('-smoke' if '--smoke' in sys.argv else ''));out.mkdir(exist_ok=True)
 p=out/'protocol.json'
 if p.exists(): assert json.loads(p.read_text())==protocol,'Protocol changed; refuse to mix results'
 else: atomic(p,protocol)
 atomic(out/'prompt-preview.json',{'index':0,'prompt':prompts[0],'prompt_tokens':len(ids[0]),'stop_token_ids':stops})
 return rows,tok,prompts,ids,stops,config,protocol,out

def main():
 a=argparse.ArgumentParser(); a.add_argument('--variant',choices=['base','sft'],required=True);a.add_argument('--prepare',action='store_true');a.add_argument('--smoke',action='store_true');args=a.parse_args();assert args.variant==IDENTITY['variant']
 rows,tok,prompts,ids,stops,config,protocol,out=prepare(args.variant)
 if args.prepare: print(json.dumps(protocol,indent=2));return
 import jax, numpy as np, wandb
 sys.path.insert(0,str(RUNTIME/'maxtext/src'))
 from maxtext import pyconfig
 from maxtext.inference.offline_engine import InputData,OfflineEngine
 def status(phase,**extra): atomic(out/'progress.json',dict(phase=phase,observed_at=time.time(),total=END-START,**extra))
 cfg=pyconfig.initialize(['eval_gemma.py',str(RUNTIME/'maxtext/src/maxtext/configs/base.yml'),*config])
 assert jax.device_count()==4 and jax.process_count()==1
 assert cfg.max_target_length-cfg.max_prefill_predict_length==2048
 atomic(out/'resolved-config.json',json.loads(json.dumps(cfg.get_keys() if hasattr(cfg,'get_keys') else (cfg.model_dump() if hasattr(cfg,'model_dump') else vars(cfg)),default=str)))
 from local_run import LocalRun
 run=LocalRun()
 atomic(out/'wandb.json',{'url':run.url,'id':run.id,'project':run.project})
 completed={}
 for start in range(START,END,4):
  p=out/f'batch-{start:04d}.jsonl'
  if p.is_file():
   batch=[json.loads(l) for l in p.read_text().splitlines()];assert [r['index'] for r in batch]==list(range(start,min(start+4,END)))
   assert all(r['protocol_hash']==protocol['protocol_hash'] for r in batch)
   completed.update({r['index']:r for r in batch})
 status('ENGINE_INIT_STARTED',completed=len(completed),wandb_url=run.url)
 engine=OfflineEngine(cfg,enable_batch_prefill=False,tokenizer=tok,eos_ids=stops)
 assert engine.max_decode_length==2048
 status('ENGINE_INIT_COMPLETE',completed=len(completed),wandb_url=run.url)
 for start in range(START,START+4 if args.smoke else END,4):
  indices=list(range(start,min(start+4,END)))
  if all(i in completed for i in indices):continue
  status('GENERATING',completed=len(completed),batch_start=start,wandb_url=run.url)
  inputs=[InputData(id=str(i),tokens=np.asarray(ids[i],dtype=np.int32),true_length=len(ids[i])) for i in indices]
  outputs=engine.batch_inference(inputs,desc=f'matched {start}'); by={int(o.index):o for o in outputs};assert set(by)==set(indices)
  batch=[]
  for i in indices:
   o=by[i];raw=[int(t) for t in o.token_ids];assert o.prompt_length==len(ids[i]);assert raw[:o.prompt_length]==ids[i]
   completion=raw[o.prompt_length:];assert 0<len(completion)<=2048
   positions=[j for j,t in enumerate(completion) if t in stops]; stop=completion[positions[0]] if positions else None
   if positions: completion=completion[:positions[0]]
   else: assert len(completion)==2048,'Unexpected early termination without EOS'
   text=tok.decode(completion,skip_special_tokens=True); pred=number(text);target=number(rows[i]['answer']);assert target
   r={'index':i,'question':rows[i]['question'],'prompt':prompts[i],'reference':rows[i]['answer'],'generated_text':text,'completion_token_ids':completion,'prompt_length':len(ids[i]),'generated_tokens':len(completion),'stop_token_id':stop,'finish_reason':'stop' if positions else 'length','predicted_number':None if not pred else str(pred),'target_number':str(target),'correct':equivalent(pred,target),'protocol_hash':protocol['protocol_hash']};batch.append(r)
  path=out/f'batch-{start:04d}.jsonl';tmp=path.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in batch));os.replace(tmp,path)
  completed.update({r['index']:r for r in batch});correct=sum(r['correct'] for r in completed.values())
  status('GENERATING',completed=len(completed),correct=correct,wandb_url=run.url)
  run.log({'completed':len(completed),'correct':correct,'accuracy':correct/len(completed)})
 if args.smoke:
  atomic(out/'smoke.json',{'phase':'SMOKE_GENERATED','completed':len(completed),'protocol_hash':protocol['protocol_hash'],'requires_text_and_stop_review':True})
  status('SMOKE_GENERATED',completed=len(completed),wandb_url=run.url);run.finish();return
 assert set(completed)==set(range(START,END))
 p=out/'generations.jsonl';p.write_text(''.join(json.dumps(completed[i],ensure_ascii=False)+'\n' for i in range(START,END)))
 summary={'phase':'COMPLETE','completed':END-START,'total':END-START,'correct':sum(r['correct'] for r in completed.values()),'truncated':sum(r['finish_reason']=='length' for r in completed.values()),'extraction_failures':sum(r['predicted_number'] is None for r in completed.values()),'protocol_hash':protocol['protocol_hash'],'generations_sha256':sha(p),'wandb_url':run.url,'observed_at':time.time()};summary['accuracy']=summary['correct']/(END-START)
 atomic(out/'summary.json',summary)
 archive=out/'completed-evaluation.tar'
 with tarfile.open(archive,'w') as tar:
  for name in ['protocol.json','resolved-config.json','generations.jsonl','summary.json','wandb.json']:tar.add(out/name,arcname=name)
 summary['archive_sha256']=sha(archive);atomic(out/'completed.json',summary);status('COMPLETE',**{k:v for k,v in summary.items() if k not in ['phase','observed_at','total']});run.summary.update(summary);run.finish()
if __name__=='__main__':main()
