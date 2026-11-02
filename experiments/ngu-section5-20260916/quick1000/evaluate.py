import os,sys,json,time,pathlib,hashlib,subprocess,importlib.metadata as md
R=pathlib.Path(__file__).parent
T=pathlib.Path('/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5')
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def canon(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def progress(phase,**kw):save(R/'progress.json',{'phase':phase,'at':time.time(),**kw})
def prepare():
 import pyarrow.parquet as pq
 from transformers import AutoTokenizer
 rows=pq.read_table(R/'data/data/train-00000-of-00001.parquet').to_pylist();assert len(rows)==10000
 indices=sorted(__import__('random').Random(1).sample(range(10000),1000));rows=[{**rows[i],'source_index':i} for i in indices]
 tok=AutoTokenizer.from_pretrained(R/'model',local_files_only=True);tok.chat_template=(R/'chat-template.jinja').read_text()
 prompts=[tok.apply_chat_template([{'role':'user','content':next(m['content'] for m in r['messages'] if m['role']=='user').strip()}],add_generation_prompt=True,tokenize=False) for r in rows]
 ids=tok(prompts,add_special_tokens=False)['input_ids']
 assert max(map(len,ids))<=2048,('Prompt length exceeds paper limit',max(map(len,ids)))
 args={'model':str(R/'model'),'hf_overrides':{'architectures':['MaxTextForCausalLM']},'additional_config':{'maxtext_config':{'model_name':'qwen3-4b','scan_layers':False,'load_parameters_path':str(R/'checkpoint/0/items'),'weight_dtype':'bfloat16','dtype':'bfloat16','allow_split_physical_axes':True}},'tensor_parallel_size':8,'max_model_len':10240,'max_num_seqs':32,'max_num_batched_tokens':4096,'gpu_memory_utilization':0.9,'seed':1,'dtype':'bfloat16','kv_cache_dtype':'auto','generation_config':'vllm','enable_prefix_caching':True}
 sampling={'n':1,'temperature':0.7,'top_p':0.8,'top_k':-1,'min_p':0.0,'max_tokens':8192,'seed':None,'stop':None,'stop_token_ids':[],'ignore_eos':False,'repetition_penalty':1.0,'presence_penalty':0.0,'frequency_penalty':0.0}
 versions={n:md.version(n) for n in ['jax','jaxlib','libtpu','flax','orbax-checkpoint','transformers','torch','numpy','vllm','tpu-inference','maxtext']}
 sources={n:sha(R/n) for n in ['evaluate.py','score.py','open_instruct/math_utils.py','chat-template.jinja','score_batch.py']}
 backend={str(p.relative_to(T/'maxtext')):sha(p) for p in [T/'maxtext/src/maxtext/integration/vllm/maxtext_vllm_adapter/adapter.py',T/'maxtext/src/maxtext/inference/maxengine/maxengine.py',T/'maxtext/src/maxtext/models/qwen3.py']}
 p={'schema_version':1,'experiment':'Qwen3-4B-Base Section 5 / D.2 Deepscaler initial difficulty','model':'Qwen/Qwen3-4B-Base','model_revision':json.loads((R/'models-metadata.json').read_text())['sha'],'training_step':0,'dataset':'mnoukhov/deepscaler-10k-rlvr','dataset_revision':json.loads((R/'datasets-metadata.json').read_text())['sha'],'split':'train','selection':'1000 rows sampled without replacement using Python Random(1), sorted by source index','sample_count':1000,'samples_per_problem':1,'total_generations':1000,'subset_seed':1,'selected_source_indices':indices,'num_fewshot':0,'exemplar_seed':None,'seed':1,'seed_note':'Engine seed 1; per-request seed unsupported by TPU JAX backend and therefore None. Historical paper seed unavailable. RNG streams differ from reference GPU vLLM.','chat_template_name':'qwen_instruct_user_boxed_math','chat_template':tok.chat_template,'system_prompt':None,'thinking_mode':'base model, no thinking prefix','dataset_sha256':sha(R/'data/data/train-00000-of-00001.parquet'),'prompt_list_sha256':canon(prompts),'prompt_token_ids_sha256':canon(ids),'max_prompt_tokens':2048,'observed_max_prompt_tokens':max(map(len,ids)),'max_new_tokens':8192,'max_model_len':10240,'eos_token_id':tok.eos_token_id,'stop_note':'Reference base generator uses model EOS only; no additional im_end stop','sampling':sampling,'engine':args,'runtime_versions':versions,'batching':{'smoke_problems':1,'subsequent_batch_size':32},'sources':sources,'backend_source_hashes':backend,'reference_code_revision':'96e70fd001af0dc710136be66300b2b795f63bbb','scorer_runtime':{'sympy':'1.14.0','antlr4-python3-runtime':'4.11.0','isolation':'dedicated scorer-venv subprocess'},'precision':{'weights':'bfloat16','compute':'bfloat16','kv_cache':'bfloat16'},'topology':{'accelerator':'v6e-8','workers':1,'devices':8,'tensor_parallelism':8},'metric':'sampled accuracy = correct / 1000; one stochastic completion per selected problem; not pass@32','verifier':'Reference MathVerifier flexible extraction: boxed, Minerva, last LaTeX, full-output fallback; is_equiv or hendrycks_is_equiv','extraction_failure_definition':'No structured candidate (full-output fallback); reported separately from incorrect','comparability':'User-authorized quick evaluation: 1000 random problems, one completion each; not paper pass@32 replication. Paper D.2 base-difficulty temperature/top-p override repository example 1.0/1.0. MaxText/vLLM TPU replaces GPU vLLM; numerical and RNG equivalence not claimed.'}
 assert tok.eos_token_id==151643
 p['protocol_hash']=canon(p)
 if (R/'protocol-quick-v1.json').exists():assert json.loads((R/'protocol-quick-v1.json').read_text())==p,'Protocol changed'
 else:save(R/'protocol-quick-v1.json',p)
 save(R/'prompt-preview.json',{'prompt':prompts[0],'token_ids':ids[0]})
 return p,rows,tok,ids

def main():
 p,rows,tok,ids=prepare()
 if sys.argv[1]=='prepare':print(json.dumps(p,indent=2));return
 assert json.loads((R/'launch-approved.json').read_text())['protocol_hash']==p['protocol_hash']
 def score(text,label):
  out=subprocess.run([str(R/'scorer-venv/bin/python'),str(R/'score_batch.py')],input=json.dumps([{'text':text,'label':label}]),capture_output=True,text=True,check=True,timeout=60)
  return json.loads(out.stdout)[0]
 assert score('The answer is \\boxed{42}','42')['correct']
 assert not score('The answer is \\boxed{41}','42')['correct']
 import maxtext.integration.vllm.maxtext_vllm_adapter as adapter
 from vllm import LLM,SamplingParams
 adapter.register();progress('ENGINE_INIT',completed=0,total=1000,protocol_hash=p['protocol_hash'])
 engine=LLM(**p['engine']);sampling=SamplingParams(**p['sampling'])
 save(R/'resolved-runtime.json',{'engine':str(engine.llm_engine.vllm_config),'sampling':str(sampling)})
 (R/'results').mkdir(exist_ok=True)
 correct=0;truncated=0;fallback=0;done=0
 batches=[[0]]+[list(range(start,min(start+32,1000))) for start in range(1,1000,32)]
 for batch in batches:
  pending=[i for i in batch if not (R/'results'/f'problem-{i:05d}.json').exists()]
  if pending:
   progress('GENERATING',completed=done,total=1000,protocol_hash=p['protocol_hash'])
   outputs=engine.generate([{'prompt_token_ids':ids[i]} for i in pending],sampling,use_tqdm=False)
   assert len(outputs)==len(pending)
   for i,o in zip(pending,outputs):
    assert list(o.prompt_token_ids)==ids[i] and len(o.outputs)==1
    q=o.outputs[0];tokens=list(q.token_ids)
    assert 0<len(tokens)<=8192 and q.finish_reason in ['stop','length']
    assert q.finish_reason!='length' or len(tokens)==8192
    text=tok.decode(tokens,skip_special_tokens=True)
    record={'problem_index':i,'source_index':rows[i]['source_index'],'ground_truth':rows[i]['ground_truth'],'protocol_hash':p['protocol_hash'],'completions':[{'index':0,'text':text,'token_ids':tokens,'generated_tokens':len(tokens),'finish_reason':q.finish_reason,'stop_reason':q.stop_reason,**score(text,rows[i]['ground_truth'])}]}
    save(R/'results'/f'problem-{i:05d}.json',record)
  for i in batch:
   record=json.loads((R/'results'/f'problem-{i:05d}.json').read_text());assert record['protocol_hash']==p['protocol_hash']
   q=record['completions'][0];correct+=q['correct'];truncated+=q['finish_reason']=='length';fallback+=q['extraction_fallback'];done+=1
  summary={'completed':done,'total':1000,'problems_completed':done,'correct':correct,'sampled_accuracy':correct/done,'truncated':truncated,'extraction_fallback':fallback,'protocol_hash':p['protocol_hash']}
  save(R/'summary.json',summary)
  if done==1:
   progress('SMOKE_REVIEW_REQUIRED',**summary)
   while not (R/'smoke-approved.json').exists():time.sleep(5)
   assert json.loads((R/'smoke-approved.json').read_text())['protocol_hash']==p['protocol_hash']
  progress('GENERATING',**summary)
 progress('COMPLETE',**summary);os._exit(0)
if __name__=='__main__':main()
