import os,sys,json,time,hashlib,importlib.metadata as md
from pathlib import Path
R=Path(__file__).parent
T=Path('/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5')
def canon(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');os.replace(t,p)
def main():
 key,mode=sys.argv[1:];d=R/key;assignment=json.loads((R/'assignment.json').read_text());selected=assignment['indices'];p=json.loads((d/'original-protocol.json').read_text());family,variant,data=key.split('-')
 rows=json.loads((R/(data+'-test.json')).read_text());assert canon(rows)==p['dataset_content_sha256']
 from transformers import AutoTokenizer
 assets=R/(family+'-assets');tok=AutoTokenizer.from_pretrained(assets,local_files_only=True)
 if family=='gemma':tok.chat_template=(R/'gemma-template.jinja').read_text()
 prompts=[tok.apply_chat_template([{'role':'user','content':r['question']+ ('\nPlease reason step by step, and put your final answer within \\boxed{}.' if data=='math' else '')}],tokenize=False,add_generation_prompt=True) for r in rows]
 assert canon(prompts)==p['prompt_list_sha256'];assert hashlib.sha256(tok.chat_template.encode()).hexdigest()==p['chat_template_sha256']
 ids=tok(prompts,add_special_tokens=False)['input_ids'];assert max(map(len,ids))<=p['max_prefill_tokens']
 stops=p['stop_token_ids'];assert sorted(set([tok.eos_token_id,tok.convert_tokens_to_ids('<turn|>' if family=='gemma' else '<|im_end|>')]))==stops
 cp=json.loads((R/'checkpoints.json').read_text())[family+'-'+variant]
 args={'model':str(assets),'hf_overrides':{'architectures':['MaxTextForCausalLM']},'additional_config':{'maxtext_config':{'model_name':'gemma4-26b' if family=='gemma' else 'qwen3.5-35b-a3b','scan_layers':family=='qwen','load_parameters_path':cp['uri'],'prefuse_moe_weights':True,'weight_dtype':'bfloat16','dtype':'bfloat16','allow_split_physical_axes':True},'sharding':{'sharding_strategy':{'enable_dp_attention':False,'tensor_parallelism':1,'expert_parallelism':8}}},'tensor_parallel_size':8,'max_model_len':p['max_target_length'],'max_num_seqs':4,'max_num_batched_tokens':4096,'gpu_memory_utilization':0.9,'seed':0,'dtype':'bfloat16','kv_cache_dtype':'auto'}
 versions={n:md.version(n) for n in ['jax','jaxlib','libtpu','flax','orbax-checkpoint','tensorstore','transformers','torch','numpy','vllm','tpu-inference','qwix']}
 old=p['protocol_hash']
 for k in ['protocol_hash','resolved_cli_overrides','engine_sha256','maxengine_sha256','runtime_versions','checkpoint_hf_source']:p.pop(k,None)
 p.update(original_protocol_hash=old,backend='MaxText vLLM adapter',checkpoint=cp['uri'],checkpoint_metadata=cp,backend_arguments=args,runtime_versions=versions,evaluator_sha256=sha(__file__),wrapper_sha256=sha(R/'wrapper.py'),runtime_environment={'NEW_MODEL_DESIGN':'1','JAX_PLATFORMS':'tpu'},tokenizer_sha256=sha(assets/'tokenizer.json'),prompt_tokens_sha256=canon(ids),top_k=-1,mini_shard_size=4,decode_slots=4,compute_dtype='bfloat16',weight_dtype='bfloat16',kv_cache_dtype='bfloat16',quantize_kvcache=False,execution_shard=assignment,topology={'accelerator':assignment['accelerator'],'workers':assignment['worker_count'],'devices':8,'independent_host_engines':False,'devices_per_engine':8,'tensor_parallelism':1,'expert_parallelism':8,'fsdp':1},completion_handling='vLLM completion-only token_ids; assert input prompt tokens; remove terminal stop token; decode skip_special_tokens',scoring_worker_sha256=sha(R/'scoring_worker.py'),source_hashes={str(f.relative_to(T/'maxtext')):sha(f) for f in [T/'maxtext/src/maxtext/inference/maxengine/maxengine.py',T/'maxtext/src/maxtext/models/qwen3_5.py',T/'maxtext/src/maxtext/layers/nnx_decoders.py',T/'maxtext/src/maxtext/utils/model_creation_utils.py']})
 p['protocol_hash']=canon(p)
 if (d/'protocol.json').exists():assert json.loads((d/'protocol.json').read_text())==p
 else:save(d/'protocol.json',p)
 save(d/'prompt-preview.json',{'prompt':prompts[0],'tokens':ids[0]})
 if mode=='prepare':print(json.dumps({'key':key,'protocol_hash':p['protocol_hash']}));return
 assert mode=='run';assert json.loads((d/'launch-approved.json').read_text())['protocol_hash']==p['protocol_hash']
 def progress(phase,completed):save(d/'progress.json',{'phase':phase,'completed':completed,'total':len(selected),'observed_at':time.time(),'protocol_hash':p['protocol_hash']})
 progress('ENGINE_INIT',0)
 # Never initialize JAX in the parent before vLLM creates its engine process.
 import maxtext.integration.vllm.maxtext_vllm_adapter as adapter
 from vllm import LLM
 from vllm.sampling_params import SamplingParams
 adapter.register();engine=LLM(**args);sampling=SamplingParams(temperature=0,top_p=1,top_k=-1,max_tokens=p['max_new_tokens'],seed=0,stop_token_ids=stops)
 save(d/'resolved-config.json',{'engine':str(engine.llm_engine.vllm_config),'sampling':str(sampling)})
 records=[]
 for start in range(0,len(selected),4):
  chosen=selected[start:start+4]
  progress('GENERATING',len(records));batch=engine.generate([{'prompt_token_ids':x} for x in [ids[i] for i in chosen]],sampling);out=[]
  for i,o in zip(chosen,batch):
   assert list(o.prompt_token_ids)==ids[i];q=o.outputs[0];tokens=list(q.token_ids);stop=q.stop_reason
   if tokens and tokens[-1] in stops:stop=tokens.pop()
   assert 0<len(tokens)<=p['max_new_tokens'];assert not any(t in stops for t in tokens)
   assert q.finish_reason in ['stop','length'];assert q.finish_reason!='length' or len(tokens)==p['max_new_tokens']
   text=tok.decode(tokens,skip_special_tokens=True)
   out.append({'index':i,'question':rows[i]['question'],'reference':rows[i]['answer'],'prompt':prompts[i],'prompt_length':len(ids[i]),'generated_text':text,'completion_token_ids':tokens,'generated_tokens':len(tokens),'finish_reason':q.finish_reason,'stop_token_id':stop,'protocol_hash':p['protocol_hash']})
  save(d/f'batch-{start:04d}.json',out);records+=out
  if start==0:
   progress('SMOKE_REVIEW_REQUIRED',len(records))
   while not (d/'smoke-approved.json').exists():time.sleep(5)
   assert json.loads((d/'smoke-approved.json').read_text())['protocol_hash']==p['protocol_hash']
  progress('GENERATING',len(records))
 save(d/'generations.json',records);progress('GENERATION_COMPLETE',len(records))
 # The tracked wrapper terminates only this process group after durable output.
 sys.stdout.flush();sys.stderr.flush();os._exit(0)
if __name__=='__main__':main()
