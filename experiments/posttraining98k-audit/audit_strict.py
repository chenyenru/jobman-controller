"""Strict answer-set audit of PostTraining9.8k (revision e714a7f).

Complements audit.py, whose answers_equivalent can accept a single member of a
multi-answer gold. Here each answer is split into a set of items and every
item must match in both directions. Answer checks only; reasoning steps are
not proved. Writes strict-flags.jsonl and strict-summary.json.
"""
import collections, json, re, sys, signal
from pathlib import Path
import pyarrow.parquet as pq
from math_verify import parse, verify

P = Path(__file__).resolve().parent
rows = pq.read_table(P / 'train-00000-of-00001.parquet').to_pylist()


def boxed(text):
    out, i = [], 0
    while True:
        j = text.find('\\boxed', i)
        if j < 0:
            return out
        k = text.find('{', j)
        if k < 0 or text[j + 6:k].strip():
            i = j + 6
            continue
        depth, m = 0, k
        while m < len(text):
            depth += {'{': 1, '}': -1}.get(text[m], 0)
            if depth == 0:
                break
            m += 1
        out.append(text[k + 1:m].strip())
        i = m + 1


SEP = re.compile(r'\\text\s*\{\s*(?:or|and|OR)\s*\}|\\(?:quad|qquad)|\s+(?:or|and)\s+|;')
PREFIX = re.compile(r'^\s*(?:[A-Za-z](?:_\{?\w+\}?)?|[A-Za-z]\([^)]*\))\s*(?:=|\\equiv)\s*')


def items(ans):
    """Split an answer into top-level items (commas only at bracket depth 0)."""
    if ans is None:
        return []
    ans = re.sub(r'\\boxed', '', ans).replace('\\left', '').replace('\\right', '')
    ans = re.sub(r'\\text\s*\{\s*\}', '', ans).strip().rstrip('.')
    parts, buf, depth = [], '', 0
    for ch in ans:
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        if ch == ',' and depth == 0:
            parts.append(buf); buf = ''
        else:
            buf += ch
    parts.append(buf)
    # A comma list of plain numbers inside one tuple/interval stays intact above;
    # a top-level comma list such as "1, 3" splits into items.
    out = []
    for p in parts:
        out += [q for q in SEP.split(p) if q and q.strip()]
    return [PREFIX.sub('', q).strip().strip('$') for q in out if q.strip()]


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout


signal.signal(signal.SIGALRM, _alarm)


def same(a, b):
    na = re.sub(r'\s|\\[,;!]|\\dfrac|\\tfrac', lambda m: '\\frac' if 'frac' in m.group() else '', a)
    nb = re.sub(r'\s|\\[,;!]|\\dfrac|\\tfrac', lambda m: '\\frac' if 'frac' in m.group() else '', b)
    if na.casefold() == nb.casefold():
        return True
    signal.alarm(5)
    try:
        return bool(verify(parse('$' + b + '$'), parse('$' + a + '$')))
    except Exception:
        return False
    finally:
        signal.alarm(0)


def set_match(pred, gold):
    if not pred or not gold:
        return False
    return all(any(same(p, g) for g in gold) for p in pred) and all(any(same(p, g) for p in pred) for g in gold)


SELF_CORRECTION = re.compile(r'\b(?:wait|mistake|contradiction|incorrect|miscalculat\w*|re-?examine|that\'s not right|doesn\'t make sense)\b', re.I)
ALL_Q = re.compile(r'\b(?:find all|determine all|all (?:possible|real|integer|positive|values|pairs|triples|solutions|functions)|list all|solutions)\b', re.I)

counts = collections.Counter()
flags = []
for i, r in enumerate(rows):
    gold = items(r['reference_answer'])
    appended = items(boxed(r['canonical_final_answer'])[0] if boxed(r['canonical_final_answer']) else r['canonical_final_answer'])
    rboxes = boxed(r['canonical_reasoning'])
    final_box = items(rboxes[-1]) if rboxes else []
    distinct = list(dict.fromkeys(rboxes))
    reasoning_items = []
    for b in distinct:  # MATH multi-answer rows box each root separately
        reasoning_items += items(b)
    f = {
        'appended_equals_gold_set': set_match(appended, gold),
        'last_box_equals_gold_set': set_match(final_box, gold),
        'all_boxes_equal_gold_set': set_match(reasoning_items, gold),
        'appended_count_differs_from_gold': len(appended) != len(gold),
        'reasoning_has_no_box': not rboxes,
        'conflicting_boxes': len(distinct) > 1 and not set_match(reasoning_items, gold),
        'self_correction_markers': len(SELF_CORRECTION.findall(r['canonical_reasoning'])),
        'asks_for_all_single_item_gold': bool(ALL_Q.search(r['problem'])) and len(gold) == 1,
    }
    ok = f['appended_equals_gold_set'] and (f['last_box_equals_gold_set'] or f['all_boxes_equal_gold_set'])
    counts.update(k for k, v in f.items() if v is True)
    counts['strict_pass'] += ok
    if not ok or f['appended_count_differs_from_gold']:
        flags.append({'row': i, 'id': r['id'], 'dataset': r['dataset'], 'gold': r['reference_answer'],
                      'gold_items': gold, 'appended': r['canonical_final_answer'], 'appended_items': appended,
                      'reasoning_boxes': distinct, 'flags': f})
    if i % 1000 == 0:
        print(i, dict(counts), flush=True)

by_ds = collections.Counter(x['dataset'] for x in flags)
summary = {'rows': len(rows), 'counts': dict(counts), 'flagged_rows': len(flags), 'flagged_by_dataset': dict(by_ds),
           'scope': 'Strict set equality of answer items with math_verify; heuristic splitting, so flags are candidates for review, not verdicts.'}
(P / 'strict-summary.json').write_text(json.dumps(summary, indent=2))
(P / 'strict-flags.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in flags))
print(json.dumps(summary, indent=2))
