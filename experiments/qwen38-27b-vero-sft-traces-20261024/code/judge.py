"""Trace audit tags for the SFT filter (manifest v8; user 2026-10-30: "also have the following: 1. Tag 1 CoT different from ground
truth 2. Logically inconsistent 3. Reasoning is weird"; chose judge Qwen3.8-27B, with the image, now at lower priority, tag only).

Host side, shared by runner.py (judge jobs) and the controller tests. Per correct trace (Vero strict, or tolerant web_action):
- det_conclusion: the answer the reasoning itself settles on (last \\boxed{} inside <think>, else the last "answer is X" there), graded
  with the same Vero matcher as the final answer -> 'match' / 'mismatch' / 'none' (tag 1, deterministic layer; every correct trace).
- judge (first JUDGE_PER_PROMPT correct + clean traces of each prompt in the job): the teacher model, thinking at low effort, sees the
  image, question, reference answer and the trace and returns JSON: cot_conclusion / cot_matches_reference (tag 1), inconsistent +
  quote pairs (tag 2), weird codes + quotes (tag 3). A tag-2 or tag-3 claim counts as verified only when its quotes occur verbatim
  (whitespace- and case-normalized) in the trace; claims and verified tags are both recorded. Nothing is filtered here.
"""
import json
import re

JUDGE_PER_PROMPT = 2
JUDGE_MAX_TOKENS = 4096
JUDGE_EFFORT = 'low'
JUDGE_OVERHEAD_TOKENS = 1400  # judge instructions + reference + chat framing, on top of the source prompt (image + question)
WEIRD = ('hallucination', 'off_topic', 'looping', 'dataset_speculation', 'coin_flip', 'garbled')

PROMPT = """You are auditing a model-written solution to a visual question, for a training-data filter. You are given the image, the question, the reference answer, and the solution: its reasoning, then its final answer. Judge the SOLUTION, not the question or the reference.

Question:
<question>
@@QUESTION@@
</question>

Reference answer: @@REFERENCE@@

Solution:
<reasoning>
@@REASONING@@
</reasoning>
<final>
@@FINAL@@
</final>

Report three things.
1. cot_conclusion: the answer the reasoning itself settles on before the final answer is written, as briefly as possible, or "none" if the reasoning never settles on one answer. cot_matches_reference: true if that answer is equivalent to the reference answer, false if it differs, null if cot_conclusion is "none".
2. inconsistent: true only if (a) a step contradicts an earlier step or an earlier observation without the solution noticing and correcting it, (b) an arithmetic or counting error changes the result, or (c) the final answer does not follow from the reasoning, including reaching the reference answer for a wrong reason. Explicit self-corrections ("wait, that is wrong, ...") are not inconsistencies. If true, give up to 3 pairs of exact quotes, each under 200 characters and copied verbatim from the solution, that show the conflict.
3. weird: the codes below that apply, else an empty list. For each code give one exact quote (under 200 characters, verbatim from the solution) as evidence.
   "hallucination": states as fact content that is not in the image or the question (invented options, labels, numbers, objects or text); approximate positions, sizes or coordinates the solution estimates from the image are not hallucinations
   "off_topic": long tangents unrelated to answering the question
   "looping": goes around in circles, repeating the same checks without progress
   "dataset_speculation": picks or justifies the answer by guessing what the dataset, benchmark or grader expects instead of from the image; merely naming or wondering about the source dataset does not count unless the answer relies on it
   "coin_flip": gives up and picks an answer arbitrarily
   "garbled": broken, nonsensical or mixed-language text

After thinking, reply with only this JSON object:
{"cot_conclusion": "...", "cot_matches_reference": true, "inconsistent": false, "inconsistent_quotes": [["...", "..."]], "weird": [], "weird_quotes": {"code": "..."}}"""

ANSWER_IS = re.compile(r'(?:final answer|the answer|answer)\s*(?:is|should be|would be|=|:)\s*[:\-]?\s*(.{1,200})', re.I)


def split_trace(text):
  head, sep, final = (text or '').partition('</think>')
  return (head.strip(), final.strip()) if sep else ((text or '').strip(), '')


def det_candidate(reasoning, vero, reward_type, ground_truth, parse_action=None):
  """The reasoning's own last answer, only when it is answer-shaped for the reward type. Raw candidate: the last non-empty
  \\boxed{} inside <think>, else the last "answer is X" there. Reduced to an option letter (multiple_choice), a number without
  $ or thousands separators (numeric), the first len(gt) integers (number_list), a parsable action (web_action); string_match keeps a
  boxed candidate unless it is a bare number for a non-numeric reference (an enumeration index), and from "answer is X" only yes/no
  for yes/no questions. Anything else -> None (no extractable conclusion; the judge covers it)."""
  boxed = [b.strip() for b in vero._extract_boxed_contents(reasoning) if b.strip()]  # pylint: disable=protected-access
  if boxed:
    c, from_box = boxed[-1], True
  else:
    m = None
    for m in ANSWER_IS.finditer(reasoning):
      pass
    if not m:
      return None
    c, from_box = re.split(r'(?<=[^\d\s])\.(?:\s|$)|\s+(?:because|since|which|so that)\b', m.group(1).split('\n')[0])[0].strip().strip('*"\'`$ '), False
  gt = str(ground_truth).strip()
  if reward_type == 'multiple_choice':
    x = re.search(r'(?<![A-Za-z])\(?([A-H])\)?(?![A-Za-z])', c)
    return x.group(1) if x else None
  if reward_type == 'numeric':
    x = re.search(r'[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?%?', c.replace('\\$', '').replace('$', ''))
    return (x.group(0).replace(',', '').rstrip('%') if '%' not in gt else x.group(0).replace(',', '')) if x else None
  if reward_type == 'number_list':
    want, got = len(re.findall(r'-?\d+', gt)), re.findall(r'-?\d+', c)
    return ', '.join(got[:want]) if want and len(got) >= want else None
  if reward_type == 'web_action':
    x = re.search(r'\{.*\}', c.replace('\\"', '"'))
    return x.group(0) if x and parse_action and parse_action(x.group(0)) and parse_action(x.group(0))[0] else None
  if reward_type == 'string_match':
    if from_box:
      return None if re.fullmatch(r'\d+', c) and not re.fullmatch(r'[\d.,\s]+', gt) else c
    x = re.match(r'(yes|no)\b', c, re.I) if gt.lower() in ('yes', 'no') else None
    return x.group(1) if x else None
  return c if from_box else None


def det_conclusion(text, ground_truth, extra, vero, tolerant=None):
  """Tag 1, deterministic layer: grade the reasoning's own last answer with the final-answer matcher. tolerant: the
  web_action_lenient module (its parser and tolerant matcher)."""
  reasoning, _ = split_trace(text)
  rt = (extra or {}).get('reward_type')
  cand = det_candidate(reasoning, vero, rt, ground_truth, tolerant.parse_action if tolerant else None)
  if cand is None:
    return dict(conclusion=None, verdict='none')
  try:
    ok = float(vero.acc_reward('\\boxed{' + cand + '}', str(ground_truth), extra_info=extra)) == 1.0
  except Exception:  # pylint: disable=broad-except
    ok = False
  if not ok and tolerant is not None and rt == 'web_action':
    ok = bool(tolerant.match(cand, ground_truth))
  return dict(conclusion=cand[:200], verdict='match' if ok else 'mismatch')


def prompt_text(question, reference, reasoning, final):
  return (PROMPT.replace('@@QUESTION@@', question).replace('@@REFERENCE@@', str(reference)).replace('@@REASONING@@', reasoning)
          .replace('@@FINAL@@', final))


def elide(reasoning, tokenizer, budget):
  """Keep the head and tail of an over-long reasoning so the judge prompt fits the engine; returns (text, omitted_tokens)."""
  ids = tokenizer.encode(reasoning, add_special_tokens=False)
  if len(ids) <= budget:
    return reasoning, 0
  half = max(budget // 2 - 16, 1)
  omitted = len(ids) - 2 * half
  return tokenizer.decode(ids[:half]) + f'\n[... {omitted} tokens omitted for length ...]\n' + tokenizer.decode(ids[-half:]), omitted


def _norm(s):
  """Whitespace-, case- and quote-character-insensitive form (judges often swap " and ' when quoting)."""
  return re.sub(r'\s+', ' ', re.sub('[\'"\u2018\u2019\u201c\u201d`]', '', str(s or ''))).strip().lower()


def parse(output, trace):
  """Judge JSON after the judge's own </think>; quotes checked against the trace (normalized substring)."""
  body = (output or '').rsplit('</think>', 1)[-1]
  i, j = body.find('{'), body.rfind('}')
  try:
    d = json.loads(body[i:j + 1]) if i >= 0 and j > i else None
  except json.JSONDecodeError:
    d = None
  if not isinstance(d, dict):
    return dict(parse_ok=False)
  t = _norm(trace)
  found = lambda q: bool(_norm(q)) and _norm(q) in t
  pairs = [q for q in d.get('inconsistent_quotes') or [] if isinstance(q, (list, tuple)) and len(q) == 2]
  wq = d.get('weird_quotes') if isinstance(d.get('weird_quotes'), dict) else {}
  weird = [w for w in d.get('weird') or [] if w in WEIRD]
  cmr = d.get('cot_matches_reference')
  return dict(parse_ok=True, cot_conclusion=str(d.get('cot_conclusion'))[:200], cot_matches_reference=cmr if isinstance(cmr, bool) else None,
              inconsistent=d.get('inconsistent') is True, inconsistent_quotes=[[str(a)[:300], str(b)[:300]] for a, b in pairs][:3],
              inconsistent_verified=d.get('inconsistent') is True and any(found(a) and found(b) for a, b in pairs),
              weird=weird, weird_quotes={w: str(wq.get(w))[:300] for w in weird if wq.get(w)},
              weird_verified=[w for w in weird if found(wq.get(w))])


def aggregate(lines, category, config):
  """Per-job counts for the summary (the controller adds them under judge:<key>)."""
  a = {}
  for rec in lines:
    for key in ('all', category, config):
      x = a.setdefault(key, dict(prompts=0, correct_traces=0, det_mismatch=0, det_none=0, judged=0, parse_fail=0, elided=0, judge_truncated=0,
                                 cot_mismatch=0, cot_none=0, inconsistent=0, inconsistent_verified=0, weird_any_verified=0,
                                 **{f'weird_{w}': 0 for w in WEIRD}, **{f'weird_{w}_verified': 0 for w in WEIRD}))
      x['prompts'] += 1
      x['correct_traces'] += len(rec['det'])
      x['det_mismatch'] += sum(d['verdict'] == 'mismatch' for d in rec['det'])
      x['det_none'] += sum(d['verdict'] == 'none' for d in rec['det'])
      for j in rec['judged']:
        x['judged'] += 1
        x['elided'] += bool(j.get('elided'))
        x['judge_truncated'] += j.get('finish_reason') == 'length'
        v = j.get('verdict') or {}
        if not v.get('parse_ok'):
          x['parse_fail'] += 1
          continue
        x['cot_mismatch'] += v['cot_matches_reference'] is False
        x['cot_none'] += v['cot_matches_reference'] is None
        x['inconsistent'] += v['inconsistent']
        x['inconsistent_verified'] += v['inconsistent_verified']
        x['weird_any_verified'] += bool(v['weird_verified'])
        for w in v['weird']:
          x[f'weird_{w}'] += 1
        for w in v['weird_verified']:
          x[f'weird_{w}_verified'] += 1
  return a
