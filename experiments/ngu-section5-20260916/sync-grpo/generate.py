import sys,random,subprocess
from common import *
import pyarrow.parquet as pq
from transformers import AutoTokenizer
step=int(sys.argv[1]);p=config();work=R/f'step-{step:05d}';work.mkdir(exist_ok=True)
rows=pq.read_table(BASE/'data/data/train-00000-of-00001.parquet').to_pylist()
tok=AutoTokenizer.from_pretrained(BASE/'model',local_files_only=True);tok.chat_template=(BASE/'chat-template.jinja').read_text()
order=list(range(len(rows)));random.Random(p['seed']).shuffle(order)
previous=None
if step:
 previous_work=R/f'step-{step-1:05d}'
 previous_path=previous_work/('batch.json' if (previous_work/'batch.json').exists() else 'data-state.json')
 previous=json.loads(previous_path.read_text())
cursor=previous['next_cursor'] if previous else 0
checkpoint=str(BASE/'checkpoint/0/items') if step==0 else str(R/f'step-{step-1:05d}'/'weights')
import maxtext.integration.vllm.maxtext_vllm_adapter as adapter
from vllm import LLM,SamplingParams
adapter.register();args=p['engine'].copy();args['additional_config']={'maxtext_config':dict(args['additional_config']['maxtext_config'],load_parameters_path=checkpoint)}
save(work/'generation-resolved.json',dict(engine=args,sampling=p['sampling'],checkpoint_step=step,requests_per_problem=16,protocol_hash=p['protocol_hash']))
phase('GENERATION_ENGINE_INIT',optimizer_step=step)
llm=LLM(**args);sampling=SamplingParams(**p['sampling'])
accepted=[];attempts=0
while len(accepted)<8:
 idx=order[cursor%len(order)];cursor+=1
 row=rows[idx];rendered=tok.apply_chat_template([{'role':'user','content':row['messages'][0]['content'].strip()}],tokenize=False,add_generation_prompt=True)
 prompt=tok(rendered,add_special_tokens=False)['input_ids']
 assert isinstance(prompt,list) and all(isinstance(t,int) for t in prompt)
 assert len(prompt)<=2048
 path=work/f'group-{attempts:05d}.json'
 if path.exists():
  group=json.loads(path.read_text());assert group['row_index']==idx and group['protocol_hash'] in p.get('accepted_rollout_protocol_hashes',[])+[p['protocol_hash']]
 else:
  phase('GENERATING',optimizer_step=step,accepted_groups=len(accepted),attempted_groups=attempts)
  results=llm.generate([{'prompt_token_ids':prompt} for _ in range(16)],sampling,use_tqdm=False)
  assert len(results)==16 and all(list(result.prompt_token_ids)==prompt and len(result.outputs)==1 for result in results)
  outputs=[result.outputs[0] for result in results]
  cs=[]
  for q in outputs:
   ids=list(q.token_ids);assert 0<len(ids)<=8192
   assert q.logprobs is not None and len(q.logprobs)==len(ids)
   logps=[float(lp[t].logprob) for t,lp in zip(ids,q.logprobs)]
   cs.append(dict(tokens=ids,behavior_logps=logps,text=tok.decode(ids,skip_special_tokens=True),finish_reason=q.finish_reason))
  scored=subprocess.run([str(BASE/'scorer-venv/bin/python'),str(BASE/'score_batch.py')],input=json.dumps([dict(text=c['text'],label=row['ground_truth']) for c in cs]),text=True,capture_output=True,check=True,timeout=600)
  rewards=json.loads(scored.stdout)
  for c,s in zip(cs,rewards):c.update(s)
  group=dict(row_index=idx,prompt=prompt,label=row['ground_truth'],completions=cs,protocol_hash=p['protocol_hash'])
  save(path,group)
 hits=sum(c['correct'] for c in group['completions'])
 if 0<hits<16:accepted.append(group)
 attempts+=1
save(work/'batch.json',dict(groups=accepted,next_cursor=cursor,attempted_groups=attempts,protocol_hash=p['protocol_hash'],generation_policy_step=step))
phase('ROLLOUT_SAVED',optimizer_step=step,accepted_groups=8,attempted_groups=attempts)
os._exit(0)
