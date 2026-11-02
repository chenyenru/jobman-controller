"""Vero chartqa_reasoning scoring: lmms_eval/tasks/chartqa/utils.py chartqa_process_results, unchanged (copied under vero/).

chartqa/utils.py imports answer_parsing (the CoT/LLM-judge path, which pulls in a vLLM judge client). chartqa_reasoning's
process_results never calls it, so a stub module that raises on use stands in for it. Aggregation as the task yaml:
mean of relaxed_overall over all docs; relaxed_human_split / relaxed_augmented_split over their own docs.
"""
import re
import sys
import types
from pathlib import Path

VERO = Path(__file__).resolve().parent / 'vero'
sys.path.insert(0, str(VERO))
_stub = types.ModuleType('lmms_eval.tasks._task_utils.answer_parsing')


def _not_used(*a, **k):
  raise RuntimeError('extract_answer_from_response is the CoT path; chartqa_reasoning does not use it')


_stub.extract_answer_from_response = _not_used
sys.modules['lmms_eval.tasks._task_utils.answer_parsing'] = _stub
from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer  # noqa: E402  pylint: disable=wrong-import-position
from lmms_eval.tasks.chartqa import utils as chartqa_utils  # noqa: E402  pylint: disable=wrong-import-position


def lenient_candidates(pred):
  """Secondary metric (user 2026-10-24: "Keep Vero + add lenient"; scoring-addendum-v1.json): the extracted answer's first line
  and first word, with markdown emphasis and trailing punctuation stripped. Qwen3.8 wraps correct answers in prose
  ("No. Madagascar's value is ...", "**Italy** has ..."), which Vero's whole-string match rejects."""
  text = (pred or '').strip()
  if not text:
    return []
  line = text.splitlines()[0].replace('**', '').replace('__', '').strip()
  word = re.split(r'[\s,:;!?()]+', line, maxsplit=1)[0]
  return [c.strip().rstrip('.').strip() for c in (line, word) if c.strip().rstrip('.').strip()]


def score_row(row):
  """Adds pred (the extracted final answer), the Vero per-doc metrics and the lenient secondary metric to a generation row."""
  doc = dict(type=row['type'], answer=row['answer'], question=row['question'])
  metrics = chartqa_utils.chartqa_process_results(doc, [row['response']])
  pred = extract_final_answer(row['response'])
  correct = metrics['relaxed_overall'] == 1.0
  lenient = correct or any(chartqa_utils.relaxed_correctness(c, row['answer']) for c in lenient_candidates(pred))
  return dict(pred=pred, metrics=metrics, correct=correct, lenient_correct=bool(lenient),
              think_closed='</think>' in (row['response'] or ''), truncated=row.get('finish_reason') == 'length')


def aggregate(rows):
  n = len(rows)
  hum = [r for r in rows if r['type'] == 'human_test']
  aug = [r for r in rows if r['type'] != 'human_test']
  mean = lambda xs, k: (sum(x['score']['metrics'][k] for x in xs) / len(xs)) if xs else None  # noqa: E731
  return dict(total=n, correct=sum(1 for r in rows if r['score']['correct']), relaxed_overall=mean(rows, 'relaxed_overall'),
              relaxed_human_split=mean(hum, 'relaxed_human_split'), human=len(hum), relaxed_augmented_split=mean(aug, 'relaxed_augmented_split'),
              augmented=len(aug), truncated=sum(1 for r in rows if r['score']['truncated']),
              think_unclosed=sum(1 for r in rows if not r['score']['think_closed']),
              empty_extraction=sum(1 for r in rows if not r['score']['pred']),
              lenient_correct=sum(1 for r in rows if r['score'].get('lenient_correct')),
              lenient_overall=(sum(1 for r in rows if r['score'].get('lenient_correct')) / n) if n else None,
              lenient_human=(sum(1 for r in hum if r['score'].get('lenient_correct')) / len(hum)) if hum else None,
              lenient_augmented=(sum(1 for r in aug if r['score'].get('lenient_correct')) / len(aug)) if aug else None)


if __name__ == '__main__':
  # self-check on known cases
  ok = score_row(dict(type='human_test', answer='14', question='q', response='reasoning...</think>\n\n14', finish_reason='stop'))
  assert ok['correct'] and ok['pred'] == '14', ok
  near = score_row(dict(type='augmented_test', answer='100', question='q', response='x</think>\n\n\\boxed{103}', finish_reason='stop'))
  assert near['correct'], near
  prose = score_row(dict(type='human_test', answer='14', question='q', response='x</think>\n\nThere are 14 items.', finish_reason='stop'))
  print('self-check ok; prose answer scored', prose['correct'], 'pred=', repr(prose['pred']))
