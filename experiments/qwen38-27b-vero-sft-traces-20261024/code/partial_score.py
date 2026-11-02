"""Shared (host + controller, no dependencies) secondary scoring and per-job aggregates for the SFT-trace run.

number_list_partial (user 2026-10-25 "try to score them"; Vero's exact matcher stays primary): the candidate is the boxed answer, or,
when there is none (mostly truncated traces), the last comma-separated run of len(gt) integers anywhere in the text; score = fraction
of positions equal to the ground truth.
"""
import re

from web_action_lenient import match as web_match


def number_list_partial(sample, ground_truth):
  gt = re.findall(r'-?\d+', str(ground_truth))
  if not gt:
    return None
  source, cand = None, []
  if sample.get('boxed'):
    cand, source = re.findall(r'-?\d+', sample['boxed']), 'boxed'
  else:
    runs = list(re.finditer(r'(?<![\d.])-?\d+(?:\s*,\s*-?\d+){%d}(?![\d.])' % (len(gt) - 1), sample.get('text') or ''))
    if runs:
      cand, source = re.findall(r'-?\d+', runs[-1].group(0)), 'text_fallback'
  hits = sum(a == b for a, b in zip(cand, gt)) if len(cand) == len(gt) else 0
  return dict(source=source, position_accuracy=hits / len(gt), exact=bool(cand) and cand == gt, n=len(gt))


def job_aggregates(recs, category, config):
  """{key: counters} for keys all / category / config / category/reward_type, and the partial-score rows + per-config totals."""
  agg, partial_rows, ptot = {}, [], dict(samples=0, position_accuracy_sum=0.0, exact=0, boxed=0, text_fallback=0, none=0)
  for x in recs:
    sm = x.get('samples') or []
    for key in ('all', category, config, f'{category}/{x.get("reward_type")}'):
      a = agg.setdefault(key, dict(prompts=0, samples=0, tokens=0, format_ok=0, correct=0, any_correct=0, truncated=0, errors=0))
      a['prompts'] += 1
      a['errors'] += bool(x.get('error'))
      a['samples'] += len(sm)
      a['tokens'] += sum(s['completion_tokens'] for s in sm)
      a['format_ok'] += sum(s['format_ok'] for s in sm)
      a['correct'] += sum(s['accuracy'] == 1.0 for s in sm)
      a['any_correct'] += any(s['accuracy'] == 1.0 for s in sm)
      a['truncated'] += sum(s['finish_reason'] == 'length' for s in sm)
      if x.get('reward_type') == 'web_action':  # tolerant parser (escaped JSON string, null/None/missing VALUE); labeled secondary
        tol = [s['accuracy'] == 1.0 or (s['format_ok'] and web_match(s['boxed'], x['ground_truth'])) for s in sm]
        a['tolerant_correct'] = a.get('tolerant_correct', 0) + sum(tol)
        a['tolerant_any'] = a.get('tolerant_any', 0) + any(tol)
    if x.get('reward_type') == 'number_list':
      ps = [number_list_partial(s, x['ground_truth']) for s in sm]
      partial_rows.append(dict(id=x['id'], partial=ps))
      for q in ps:
        if q:
          ptot['samples'] += 1
          ptot['position_accuracy_sum'] += q['position_accuracy']
          ptot['exact'] += q['exact']
          ptot[q['source'] or 'none'] += 1
  return agg, partial_rows, (ptot if partial_rows else None)
