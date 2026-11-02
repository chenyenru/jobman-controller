import collections,hashlib,json,re
from pathlib import Path
R=Path('/home/rebecca/vllm-eval-reruns-20260916')
OUT=Path(__file__).parent
canon=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
tokenizer=Path('/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets/tokenizer.json')
added=json.loads(tokenizer.read_text())['added_tokens'];special={a['id']:a['content'] for a in added if a.get('special')}
report={}
for key in ['gemma-base-math','gemma-sft-math']:
 d=R/key;p=json.loads((d/'protocol.json').read_text());rows=json.loads((d/'generations.json').read_text());summary=json.loads((d/'verified-summary.json').read_text())
 manifest=dict(p);ph=manifest.pop('protocol_hash')
 assert canon(manifest)==ph
 assert [x['index'] for x in rows]==list(range(p['examples']))
 assert all(x['protocol_hash']==ph for x in rows)
 assert canon([x['prompt'] for x in rows])==p['prompt_list_sha256']
 assert all(x['question']==ref['question'] and x['reference']==ref['answer'] for x,ref in zip(rows,json.loads((R/'math-test.json').read_text()),strict=True))
 assert all(len(x['completion_token_ids'])==x['generated_tokens']<=p['max_new_tokens'] for x in rows)
 assert all(not(set(x['completion_token_ids'])&set(p['stop_token_ids'])) for x in rows)
 assert all(x['finish_reason']!='length' or x['generated_tokens']==p['max_new_tokens'] for x in rows)
 assert hashlib.sha256(tokenizer.read_bytes()).hexdigest()==p['tokenizer_sha256']
 stats={name:sum(check(x) for x in rows) for name,check in {
  'correct':lambda x:x['correct'],'extraction_failures':lambda x:x['extraction_failed'],
  'truncated':lambda x:x['finish_reason']=='length',
  'repeated_character_40':lambda x:bool(re.search(r'(.)\1{39}',x['generated_text'])),
  'contains_old_less_than_corruption':lambda x:'<<<<<<<<' in x['generated_text'],
  'echoed_instruction':lambda x:'Please reason step by step, and put your final answer within \\boxed{}.' in x['generated_text'],
  'contains_new_turn_token_105':lambda x:105 in x['completion_token_ids'],
  'identical_line_at_least_5_times':lambda x:max(collections.Counter(t.strip() for t in x['generated_text'].splitlines() if len(t.strip())>=10).values(),default=0)>=5,
 }.items()}
 for k in ['correct','extraction_failures','truncated']:assert stats[k]==summary[k]
 counts=collections.Counter(t for x in rows for t in x['completion_token_ids'] if t in special)
 report[key]={'checks_passed':['manifest hash','all 500 row indices','per-row protocol','rendered prompt hash','question/gold dataset alignment','completion length','stop exclusion','truncation length','tokenizer hash','summary recount'],
  'counts':stats,'special_tokens_in_completions':{special[t]:n for t,n in counts.items()},
  'first_four':[{k:x[k] for k in ['index','correct','extraction_failed','finish_reason']} for x in rows[:4]],
  'provenance_gaps':['source_hashes lacks actual vLLM adapter and TPU inference code','scoring_worker_sha256 identifies unused helper; actual scoring is inline in controller.py', 'kvcache_source_sha256 inherited from original OfflineEngine manifest']}
(OUT/'saved-evaluation-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
