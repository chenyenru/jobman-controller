"""Token lengths of every RL prompt as the rollout and MaxText's long-prompt filter see them (controller, tools venv).

MaxText drops prompts whose tokenizer.tokenize(prompt) exceeds max_prefill_predict_length (2048) before slicing the data;
a dropped row would shift every later step. tunix's vLLM sampler encodes the prompt and dedups the leading <bos>.
"""
import json, sys
from pathlib import Path
import pyarrow.parquet as pq
import transformers
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'reward'))
import pt98k_process_data as D
tok = transformers.AutoTokenizer.from_pretrained('/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets')
rows = pq.read_table(HERE / 'data/A/train.parquet').to_pylist()   # run A = all 9,888 rows once
filt = [len(tok.tokenize(D.render(r['question']))) for r in rows]
ids = [tok.encode(D.render(r['question'])) for r in rows]
dedup = [len(x) - (1 if len(x) > 1 and x[0] == x[1] == tok.bos_token_id else 0) for x in ids]
out = dict(rows=len(rows), filter_tokens_max=max(filt), rollout_tokens_max=max(dedup), prompt_slot=2048,
           over_slot=sum(n > 2048 for n in filt), bos_id=tok.bos_token_id, first_ids=ids[0][:6])
(HERE / 'data/prompt-lengths.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out))
assert out['over_slot'] == 0
