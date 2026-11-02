"""Reward sanity check (eval venv, CPU): the SFT's own targets, scored as completions through the RL data processor and
reward functions, must earn the full reward 1.1; also records how many need the canonical answer."""
import collections, json, sys, time
from pathlib import Path
import pyarrow.parquet as pq
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'reward'))
import pt98k_process_data as D
import pt98k_reward as R


class Tok:  # renders like the RL tokenizer with chat_template_path set to the SFT template
  def apply_chat_template(self, messages, tokenize, add_generation_prompt):
    assert not tokenize and add_generation_prompt and len(messages) == 1
    return '<bos><|turn>user\n' + messages[0]['content'] + '<turn|>\n<|turn>model\n'


rows = pq.read_table('/home/rebecca/gemma4-posttraining98k-sft-20261020/data/raw/train-00000-of-00001.parquet').to_pylist()
t0 = time.time(); stats = collections.Counter(); bad = []
for i, r in enumerate(rows):
  x = D.process_data('pt98k', Tok(), None, None, dict(question=r['messages'][0]['content'], reference_answer=r['reference_answer'],
                                                      canonical_final_answer=r['canonical_final_answer'], row_index=i, rl_step=1))
  target = r['messages'][1]['content']
  kw = {k: [v] for k, v in x.items() if k != 'prompts'}
  total = R.pt98k_correctness([x['prompts']], [target], None, **kw)[0] + R.pt98k_format([x['prompts']], [target], None, **kw)[0]
  ref_only = R.correct(target, x['reference_answer'], x['question'])
  stats['question_is_problem'] += x['question'] == r['problem']
  stats['full_reward'] += abs(total - 1.1) < 1e-9
  stats['correct_reference_only'] += ref_only
  if abs(total - 1.1) > 1e-9 or not ref_only:
    bad.append(dict(i=i, id=r['id'], reference=r['reference_answer'], canonical=r['canonical_final_answer'], reward=total,
                    correct_reference_only=ref_only, tail=target[-160:]))
out = dict(rows=len(rows), seconds=round(time.time() - t0, 1), **stats, exceptions=bad)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps({k: v for k, v in out.items() if k != 'exceptions'}), [b['id'] for b in bad])
assert stats['full_reward'] == len(rows)
