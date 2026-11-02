import sys,random,subprocess
from common import *
import pyarrow.parquet as pq
from transformers import AutoTokenizer
step=0;p=config();work=R/f'step-{step:05d}';work.mkdir(exist_ok=True)
rows=pq.read_table(BASE/'data/data/train-00000-of-00001.parquet').to_pylist()
tok=AutoTokenizer.from_pretrained(BASE/'model',local_files_only=True);tok.chat_template=(BASE/'chat-template.jinja').read_text()
order=list(range(len(rows)));random.Random(p['seed']).shuffle(order)
previous=json.loads((R/f'step-{step-1:05d}'/'batch.json').read_text()) if step else None
cursor=previous['next_cursor'] if previous else 0
checkpoint=str(BASE/'checkpoint/0/items') if step==0 else str(R/f'step-{step-1:05d}'/'weights')
import maxtext.integration.vllm.maxtext_vllm_adapter as adapter
from vllm import LLM,SamplingParams
adapter.register();args=p['engine'].copy();args['additional_config']={'maxtext_config':dict(args['additional_config']['maxtext_config'],load_parameters_path=checkpoint)}
phase('SAMPLING_DIAGNOSTIC_INIT',optimizer_step=1)
llm=LLM(**args);sampling=SamplingParams(**p['sampling'])

import numpy as np
batch=json.loads((R/'step-00000/batch.json').read_text());expected=np.load(R/'base-first-token-logps.npz')['logps'];results=[]
for mode in ['grouped','separate']:
 for gi in [0,3,6,7]:
  args=p['sampling'].copy();args.update(n=16 if mode=='grouped' else 1,max_tokens=64)
  prompts=[{'prompt_token_ids':batch['groups'][gi]['prompt']}]*(1 if mode=='grouped' else 16)
  outputs=llm.generate(prompts,SamplingParams(**args),use_tqdm=False)
  for q in [q for o in outputs for q in o.outputs]:
   t=q.token_ids[0];behavior=float(q.logprobs[0][t].logprob);actor=float(expected[gi,t])
   results.append(dict(mode=mode,group=gi,token=t,text=tok.decode([t]),actor=actor,behavior=behavior,difference=actor-behavior))
  save(R/'sampling-probe.json',results)
phase('SAMPLING_DIAGNOSTIC_SAVED',optimizer_step=1)
os._exit(0)
