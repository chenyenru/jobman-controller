import json,shlex
from pathlib import Path
from replacement_transport import for_claim
R=Path(__file__).parent;t=for_claim(json.loads((R/'replacement-attempt.json').read_text())['run_id'])
code=r'''
import json,pathlib,hashlib,subprocess,os,time,collections
from transformers import AutoTokenizer
import pyarrow.parquet as pq
R=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo');B=R.parent
raw=(R/'step-00012/batch.json').read_bytes();batch=json.loads(raw);rows=pq.read_table(B/'data/data/train-00000-of-00001.parquet').to_pylist();tok=AutoTokenizer.from_pretrained(B/'model',local_files_only=True);tok.chat_template=(B/'chat-template.jinja').read_text()
inputs=[];saved=[];prompts=[];ends=collections.Counter()
for g in batch['groups']:
 row=rows[g['row_index']];text=tok.apply_chat_template([{'role':'user','content':row['messages'][0]['content'].strip()}],tokenize=False,add_generation_prompt=True)
 assert tok(text,add_special_tokens=False)['input_ids']==g['prompt'];assert row['ground_truth']==g['label']
 prompts.append({'row':g['row_index'],'prompt':row['messages'][0]['content'][:1200]})
 for c in g['completions']:
  assert tok.decode(c['tokens'],skip_special_tokens=True)==c['text']
  inputs.append({'text':c['text'],'label':g['label']});saved.append(c['correct']);ends[(c['finish_reason'],c['tokens'][-1])]+=1
res=subprocess.run([str(B/'scorer-venv/bin/python'),str(B/'score_batch.py')],input=json.dumps(inputs),text=True,capture_output=True,check=True,timeout=180,env=dict(os.environ,PYTHONPATH=str(B/'upstream')))
scored=json.loads(res.stdout);assert [c['correct'] for c in scored]==saved
result={'at':time.time(),'batch_sha256':hashlib.sha256(raw).hexdigest(),'prompt_alignment_passed':True,'decoding_passed':True,'reward_recheck_passed':True,'correct':sum(saved),'total':len(saved),'ending_counts':[{ 'finish':k[0],'last_token':k[1],'count':v} for k,v in ends.items()],'prompt_samples':prompts}
(R/'replacement-staging/rollout-validation.json').write_text(json.dumps(result));print(json.dumps(result))
'''
command='JAX_PLATFORMS=cpu /home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5/venv/bin/python -c '+shlex.quote(code)
x=json.loads(t.ssh(command,timeout=300));(R/'replacement-monitor/rollout-validation.json').write_text(json.dumps(x,indent=2));print(json.dumps(x))
