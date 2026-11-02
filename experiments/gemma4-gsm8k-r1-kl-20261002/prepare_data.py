"""Tokenize both GSM8K demonstration columns once, on the controller, with the pinned Gemma 4 tokenizer.

Each scored sequence is the SFT chat rendering of (problem, completion) without the trailing newline:
  <bos><|turn>user\n{problem}<turn|>\n<|turn>model\n{completion}<turn|>
Scored tokens are every token after the generation prompt, including the closing <turn|>.
"""
import gzip, hashlib, json, sys
from pathlib import Path
from transformers import AutoTokenizer

R = Path(__file__).resolve().parent
SFT = Path('/home/rebecca/gemma4-26b-gsm8k-distilled-sft-20260912')
SOURCE = Path('/home/rebecca/gsm8k-distilled-20260912/source/records.json')
SOURCE_SHA = 'd6acf6f44960ddad44a12db0f4c99dd8e1b436862ff2ec5c0787a7027bce3e7f'
COLUMNS = {'human_reference': 'groud_truth_solution', 'r1_synthetic_cot': 'reasoning_solution'}


def sha(b): return hashlib.sha256(b).hexdigest()


def main():
  raw = SOURCE.read_bytes(); assert sha(raw) == SOURCE_SHA
  rows = json.loads(raw); assert len(rows) == 7455 and len({r['id'] for r in rows}) == 7455
  tok = AutoTokenizer.from_pretrained(SFT / 'model-assets', local_files_only=True)
  template = (SFT / 'chat_template.jinja').read_text(); tok.chat_template = template
  end_id = tok.convert_tokens_to_ids('<turn|>'); assert tok.convert_ids_to_tokens(end_id) == '<turn|>'
  out = dict(columns={}, rows=[dict(index=i, id=r['id'], boxed_answer_success=bool(r['boxed_answer_success'])) for i, r in enumerate(rows)])
  stats = {}
  for key, col in COLUMNS.items():
    assert all(isinstance(r[col], str) and r[col].strip() for r in rows)
    prompts = [tok.apply_chat_template([dict(role='user', content=r['problem'])], tokenize=False, add_generation_prompt=True) for r in rows]
    fulls = [p + r[col] + '<turn|>' for p, r in zip(prompts, rows)]
    # Verify the rendering equals the SFT template output (minus its trailing newline).
    for i in (0, 1, 7454):
      ref = tok.apply_chat_template([dict(role='user', content=rows[i]['problem']), dict(role='assistant', content=rows[i][col])], tokenize=False)
      assert ref == fulls[i] + '\n', i
    p_ids = tok(prompts, add_special_tokens=False)['input_ids']
    enc = tok(fulls, add_special_tokens=False, return_offsets_mapping=True)
    seqs = []
    for i, r in enumerate(rows):
      ids = enc['input_ids'][i]; n_prompt = len(p_ids[i])
      assert ids[:n_prompt] == p_ids[i] and ids[-1] == end_id and ids[0] == tok.bos_token_id and len(ids) > n_prompt
      think_end = None
      if key == 'r1_synthetic_cot':
        c = fulls[i].find('</think>', len(prompts[i]))
        if c >= 0:
          stop = c + len('</think>')
          # number of scored tokens whose span starts before the end of </think>
          think_end = sum(1 for (s, _e) in enc['offset_mapping'][i][n_prompt:] if s < stop)
      seqs.append(dict(ids=ids, prompt_len=n_prompt, think_tokens=think_end))
    out['columns'][key] = dict(source_column=col, seqs=seqs)
    L = sorted(len(s['ids']) for s in seqs)
    stats[key] = dict(source_column=col, sequences=len(seqs), max_len=L[-1], p99_len=L[int(len(L) * .99)],
                      scored_tokens=sum(len(s['ids']) - s['prompt_len'] for s in seqs),
                      missing_think_close=sum(1 for s in seqs if key == 'r1_synthetic_cot' and s['think_tokens'] is None))
  blob = gzip.compress(json.dumps(out, separators=(',', ':')).encode(), mtime=0)
  (R / 'data').mkdir(exist_ok=True); (R / 'data/ids.json.gz').write_bytes(blob)
  manifest = dict(dataset='camel-ai/gsm8k_distilled', dataset_revision='8bcb2469f88500aa997f70624aad7db76c2a1021',
                  dataset_file='records/records.json', dataset_sha256=SOURCE_SHA, rows=len(rows), selection='all rows (train records), including 529 boxed_answer_success=false',
                  tokenizer='google/gemma-4-26B-A4B@24548b62aa021d562695c04aaf7758a1ea47990b', tokenizer_json_sha256=sha((SFT / 'model-assets/tokenizer.json').read_bytes()),
                  chat_template_sha256=sha(template.encode()), rendering='<bos><|turn>user\\n{problem}<turn|>\\n<|turn>model\\n{completion}<turn|>',
                  scored_span='all completion tokens plus closing <turn|>; prompt tokens conditioned on, not scored',
                  prepare_data_sha256=sha(Path(__file__).read_bytes()), ids_sha256=sha(blob), stats=stats)
  (R / 'data/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
  print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
  main()
