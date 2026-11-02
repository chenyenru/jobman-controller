"""Rewards of the Gemma 4 26B-A4B PostTraining9.8k SFT -> RLVR (beta 0) continuations.

MaxText loads each function by name (reward_functions_path / reward_functions); the total reward is their sum:
- pt98k_correctness: 1.0 when the completion's answer matches the row's reference_answer or its canonical_final_answer
  (unboxed) under the SFT eval's primary grader (eval/inputs/answers.py, sha256 fe6cb885...): scored text = the
  completion after its last </think> (the whole completion when there is none); correct when
  extract_final_answer(scored, problem=question) parses and answers_equivalent(parsed.normalized, gold, problem=question).
  Same function and scored text as the held-out eval (manifest v3, score.py, gold = reference_answer). The canonical
  answer is also accepted because 3 of the 9,888 SFT targets end in the dataset's documented accepted alternative
  (data/sft-target-reward-check.json): with both, every SFT target scores 1.0; with reference_answer alone 9,885 do.
- pt98k_format: 0.1 for the target format, the eval's format_ok diagnostic: '<think>' and '</think>' present and exactly
  one closed \\boxed{} after the last </think>. This is the GSM8K recipe's exact-format term (reward_exact_format_match
  0.1 for <reasoning>...</reasoning>...<answer>...</answer>) applied to the 9.8k target <think>...</think>\\n\\boxed{...};
  the GSM8K partial-format term was 0 and its penalties 0, so neither has a counterpart.
GSM8K's correctness reward was also 1.0 (exact, whitespace-normalized or math-verify match), so the maximum is 1.1 in both.

Scored text vs the eval (review 2026-10-21, Fable S4): rollouts stop at <eos>, <|turn> (105) or <turn|> (106); the eval
stops only at <turn|> or <eos>. When a rollout ends at <|turn>, its scored text equals the eval's turn-cut text (the
completion up to the first <|turn>), not the eval's primary text, which would run on into an invented user turn. Each
reward call prints GRPO_REWARD_STATS with that fraction (ended_at_turn_open), parse failures and grader errors.
Grader loading and its integrity check fail loudly (review 2026-10-21): a missing or changed answers.py stops the run
instead of scoring every completion 0; only per-answer grading exceptions score 0, and they are counted.
"""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

CORRECT_REWARD = 1.0
FORMAT_REWARD = 0.1
ANSWERS_SHA256 = 'fe6cb885ce4857bd5c5b91dd404319bba1f33b9c8e7aa585f03143dd39555909'
_ANSWERS = None


def answers():
  global _ANSWERS
  if _ANSWERS is None:
    path = Path(__file__).resolve().parent / 'answers.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != ANSWERS_SHA256:
      raise RuntimeError('answers.py differs from the eval primary grader')
    spec = importlib.util.spec_from_file_location('pt98k_eval_answers', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # answers.py declares dataclasses, which look their module up
    spec.loader.exec_module(module)
    _ANSWERS = module
  return _ANSWERS


STOP_STRINGS = ('<turn|>', '<|turn>', '<eos>')  # stop ids 106, 105, 1


def eval_text(text):
  """The completion as the eval scores it: the rollout's decoded text keeps its stop token, the eval's text has none."""
  stripped = True
  while stripped:
    stripped = False
    for s in STOP_STRINGS:
      if text.endswith(s):
        text, stripped = text[:-len(s)], True
  return text


def scored_text(text):
  return text.rsplit('</think>', 1)[1] if '</think>' in text else text


def _boxes_after_think(text):
  """(closed, unclosed) \\boxed{...} counts after the last </think> (eval score.balanced_boxed)."""
  post = text.rsplit('</think>', 1)[1]
  closed = unclosed = 0
  pos = 0
  while True:
    i = post.find('\\boxed', pos)
    if i < 0:
      return closed, unclosed
    j = i + len('\\boxed')
    while j < len(post) and post[j].isspace():
      j += 1
    if j >= len(post) or post[j] != '{':
      pos = j
      continue
    depth = 0
    for k in range(j, len(post)):
      if post[k] == '{':
        depth += 1
      elif post[k] == '}':
        depth -= 1
        if depth == 0:
          closed += 1
          pos = k + 1
          break
    else:
      unclosed += 1
      return closed, unclosed


def format_ok(text):
  if '<think>' not in text or '</think>' not in text:
    return False
  closed, unclosed = _boxes_after_think(text)
  return closed == 1 and unclosed == 0


def grade(text, gold, question, a):
  """(correct, parsed) under the eval primary grader."""
  parsed = a.extract_final_answer(scored_text(text), problem=question)
  return bool(parsed.parse_success and a.answers_equivalent(parsed.normalized, gold, problem=question)), parsed.parse_success


def correct(text, gold, question):
  return grade(text, gold, question, answers())[0]


def _as_list(value, n):
  value = list(value.tolist() if hasattr(value, 'tolist') else value)
  if len(value) != n:
    raise ValueError(f'{len(value)} values for {n} completions')
  return [v.decode() if isinstance(v, bytes) else v for v in value]


def pt98k_correctness(prompts, completions, tmvp_config=None, **kwargs):
  del tmvp_config
  n = len(completions)
  assert len(prompts) == n
  references = _as_list(kwargs['reference_answer'], n)
  canonicals = _as_list(kwargs['canonical_answer'], n)
  questions = _as_list(kwargs['question'], n)
  a = answers()  # loading or integrity failures raise here, before any scoring
  scores, stats = [], dict(n=n, correct=0, parse_failures=0, grader_errors=0, ended_at_turn_open=0, format_ok=0, has_think_close=0)
  for raw, reference, canonical, question in zip(completions, references, canonicals, questions):
    stats['ended_at_turn_open'] += raw.endswith('<|turn>')
    text = eval_text(raw)
    stats['format_ok'] += format_ok(text)            # run C starts from the base: no <think> format (eval: 0/445 format-ok)
    stats['has_think_close'] += '</think>' in text   # without it the whole completion is scored, as in the eval
    try:
      ok, parsed = grade(text, reference, question, a)
      if not ok and canonical != reference:
        ok = grade(text, canonical, question, a)[0]
      stats['parse_failures'] += not parsed
    except Exception:  # pylint: disable=broad-except  # one answer's grading crash scores 0, as an unparsable answer
      ok = False
      stats['grader_errors'] += 1
    stats['correct'] += ok
    scores.append(CORRECT_REWARD if ok else 0.0)
  print('GRPO_REWARD_STATS ' + json.dumps(stats), flush=True)
  audit = os.environ.get('GRPO_AUDIT_DIR')
  if audit and os.environ.get('GRPO_WORKER') == '0':   # worker 0 keeps the per-call record (Fable re-review N4)
    with open(os.path.join(audit, 'reward-stats.jsonl'), 'a') as handle:
      handle.write(json.dumps(stats) + '\n')
  return scores


def pt98k_format(prompts, completions, tmvp_config=None, **kwargs):
  del tmvp_config, kwargs
  assert len(prompts) == len(completions)
  return [FORMAT_REWARD if format_ok(eval_text(text)) else 0.0 for text in completions]
