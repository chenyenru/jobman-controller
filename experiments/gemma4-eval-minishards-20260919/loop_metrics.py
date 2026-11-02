"""Degeneration metrics computed from a completion's token IDs (no model needed).

exact_loop        the shortest token block repeating >= MIN_REPEATS times back-to-back up
                  to the end of the stream, extended backwards to where the repetition began
ngram_repeat_rate share of n-grams in the tail window already seen earlier in the stream
tail_compression  zlib size / raw size of the tail tokens (loops compress very well)
answer_reached    first position where the gold answer appears in the reasoning, so a
                  wrong final answer can be split into "never reached" vs "reached, then lost"
"""

import re
import zlib
from array import array
from decimal import Decimal, InvalidOperation

MIN_REPEATS = 3
MAX_PERIOD = 2048
MIN_LOOP_TOKENS = 64      # shorter repeated tails (e.g. a closing "\n\n") are not loops
TAIL_WINDOW = 1024
NGRAM = 8


def exact_loop(ids, min_repeats=MIN_REPEATS, max_period=MAX_PERIOD, min_tokens=MIN_LOOP_TOKENS):
  """Return {looped, period, repeats, onset, loop_tokens} for a token-ID list."""
  n = len(ids)
  none = dict(looped=False, period=None, repeats=0, onset=None, loop_tokens=0)
  for p in range(1, min(max_period, n // min_repeats) + 1):
    tail = ids[n - p:]
    if all(ids[n - (k + 1) * p:n - k * p] == tail for k in range(1, min_repeats)):
      start = n - min_repeats * p
      while start - p >= 0 and ids[start - p:start] == ids[start:start + p]:
        start -= p
      # the loop may begin part-way through a period
      while start > 0 and ids[start - 1] == ids[start - 1 + p]:
        start -= 1
      span = n - start
      if span < min_tokens:
        return none
      return dict(looped=True, period=p, repeats=span // p, onset=start, loop_tokens=span)
  return none


def ngram_repeat_rate(ids, n=NGRAM, window=TAIL_WINDOW):
  """Fraction of n-grams in the last `window` tokens that occurred earlier in the stream."""
  if len(ids) < n + 1:
    return 0.0
  seen, repeats, total = set(), 0, 0
  tail_start = max(0, len(ids) - window)
  for i in range(len(ids) - n + 1):
    g = tuple(ids[i:i + n])
    if i >= tail_start:
      total += 1
      repeats += g in seen
    seen.add(g)
  return repeats / total if total else 0.0


def tail_compression(ids, window=TAIL_WINDOW):
  """zlib-compressed size over raw size for the last `window` tokens (lower = more repetitive)."""
  raw = array('I', ids[-window:]).tobytes()
  return len(zlib.compress(raw, 9)) / len(raw) if raw else 1.0


_NUM = re.compile(r'-?\d[\d,]*(?:\.\d+)?')


def _dec(s):
  try:
    return Decimal(s.replace(',', ''))
  except InvalidOperation:
    return None


def first_numeric_match(text, gold):
  """Character offset of the first number in `text` equal to `gold` (GSM8K), else None."""
  g = _dec(gold)
  if g is None:
    return None
  for m in _NUM.finditer(text):
    v = _dec(m.group())
    if v is not None and v == g:
      return m.start()
  return None


_STATED = re.compile(r'(=|\bis|\bare|\bbe|\bgets?|\bearns?|\bpays?|\bcosts?|\btotal|\banswer|\bboxed\{|####)[^.\n]{0,12}$', re.I)


def first_stated_match(text, gold, question=''):
  """Like first_numeric_match, but only counts the gold number where it is stated as a result
  ("= 25,000", "is $25,000", "answer ... 25000", "\\boxed{25000}") and only if the gold value
  does not already appear in the question (restating a given is not reaching the answer)."""
  g = _dec(gold)
  if g is None or first_numeric_match(question, gold) is not None:
    return None
  for m in _NUM.finditer(text):
    v = _dec(m.group())
    if v is not None and v == g and _STATED.search(text[max(0, m.start() - 40):m.start()]):
      return m.start()
  return None


def outcome(correct, looped, reached, truncated):
  """One label per output."""
  if correct:
    return 'correct'
  if reached is not None:
    return 'reached_then_lost'
  if looped or truncated:
    return 'loop_or_limit_never_reached'
  return 'wrong_never_reached'
