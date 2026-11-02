"""Read-only analysis of one checkpoint's held-out-445 rollouts from the Gemma 4 26B-A4B PostTraining9.8k SFT eval
(manifest v7), paired with base step 0 on the same question ids.

Reads only the eval's scored rows (results/<label>/generations.jsonl when the label is complete, otherwise
results/<label>/jobs/heldout445-*.scored.jsonl) and writes stats.json, tables.md and samples.md into --out.
Scores are taken as recorded by the eval's score.py (primary answers.py, strict Math-Verify, turn-cut sensitivity);
nothing is re-scored or regenerated. Extra diagnostics below are descriptive and do not change any score.

  python3 -I analyze.py --label sft-update618 --base base-step0 --out <dir>
"""
import argparse
import collections
import json
import math
from pathlib import Path
import re
import statistics
import unicodedata

EVAL = Path('/home/rebecca/gemma4-posttraining98k-sft-20261020/eval')
SOURCES = ['math', 'omni_math', 'olympiadbench', 'numina_olympiads_ref', 'olymmath']
STOP_NAMES = {106: '<turn|>', 1: '<eos>'}
# Chat-template / role tokens of other model families that a base or degenerate model can emit as text.
FOREIGN_TEMPLATE = ['<|im_start|>', '<|im_end|>', '<|endoftext|>', '<|eot_id|>', '<|start_header_id|>', '<|begin_of_text|>',
                    '<|user|>', '<|assistant|>', '<answer>']
TRAIN_COMPLETION_TOKENS = dict(p50=489, p99=2237, max=8140)  # data/manifest.json (completion incl. <turn|>\n)


def load(label):
  d = EVAL / 'results' / label
  gen = d / 'generations.jsonl'
  if gen.exists():
    files = [gen]
  else:
    files = sorted((d / 'jobs').glob('heldout445-*.scored.jsonl')) if (d / 'jobs').exists() else []
  rows, dup = {}, []
  for f in files:
    for line in f.read_text().splitlines():
      r = json.loads(line)
      if r['dataset'] != 'heldout445':
        continue
      if r['index'] in rows:
        dup.append(r['index'])
      rows[r['index']] = r
  return rows, [str(f) for f in files], dup


def pct(values, q):
  if not values:
    return None
  s = sorted(values)
  k = (len(s) - 1) * q
  f, c = math.floor(k), math.ceil(k)
  return s[f] if f == c else round(s[f] + (s[c] - s[f]) * (k - f), 1)


def mcnemar(a, o):
  """Exact two-sided McNemar on paired booleans. b = base only, c = other only (as score.py mcnemar)."""
  b = sum(1 for k in a if a[k] and not o[k])
  c = sum(1 for k in a if o[k] and not a[k])
  n = b + c
  p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
  return dict(n=len(a), base_correct=sum(a.values()), other_correct=sum(o.values()), b_base_only=b, c_other_only=c,
              both=sum(1 for k in a if a[k] and o[k]), neither=sum(1 for k in a if not a[k] and not o[k]), p_two_sided=p)


def unescaped_brace_balance(text):
  t = text.replace('\\{', '').replace('\\}', '')
  return t.count('{') - t.count('}')


def other_letters(text):
  """Letters outside Latin/Greek/math alphabets, grouped by the first word of their Unicode name (e.g. THAI, CJK, HANGUL)."""
  found = collections.Counter()
  for ch in text:
    if ord(ch) < 0x250 or not unicodedata.category(ch).startswith('L'):
      continue
    name = unicodedata.name(ch, '')
    if name.startswith(('LATIN', 'GREEK', 'MATHEMATICAL', 'MODIFIER', 'SCRIPT', 'DOUBLE-STRUCK', 'BLACK-LETTER', 'PLANCK')):
      continue
    found[name.split(' ')[0]] += 1
  return found


def extra(r):
  """Descriptive per-row checks beyond the eval's diagnostics."""
  text, ws = r['text'], r.get('text_with_special', r['text'])
  st = text.rsplit('</think>', 1)[1] if '</think>' in text else text
  tail_after_think = st.strip() if '</think>' in text else None
  boxed_open = len(re.findall(r'\\boxed\s*\{', st))
  return dict(
      starts_with_think=text.lstrip().startswith('<think>'),
      think_open_count=text.count('<think>'), think_close_count=text.count('</think>'),
      boxed_total=len(re.findall(r'\\boxed\s*\{', text)), boxed_in_scored=boxed_open,
      boxed_only_after_think=bool(tail_after_think is not None and re.fullmatch(r'\\boxed\s*\{.*\}', tail_after_think, re.S)),
      tail_after_think=(tail_after_think[:120] if tail_after_think is not None else None),
      brace_balance_scored=unescaped_brace_balance(st),
      double_close_after_box=bool(re.search(r'\\boxed\s*\{[^{}]*\}\}', st)),
      has_fake_turn=(r['turn_cut']['cut_at'] is not None) if 'turn_cut' in r else ('<|turn>' in ws),
      foreign_template=[t for t in FOREIGN_TEMPLATE if t in ws],
      other_letters=dict(other_letters(text)),
      replacement_char='\ufffd' in text)


def stop_kind(r):
  if r['finish_reason'] == 'length':
    return 'length'
  return STOP_NAMES.get(r['stop_token_id'], f'stop:{r["stop_token_id"]}')


def summarize(rows):
  rs = list(rows.values())
  n = len(rs)
  if not n:
    return dict(n=0)
  x = [extra(r) for r in rs]
  lengths = [r['generated_tokens'] for r in rs]
  d = [r['diagnostics'] for r in rs]
  langs = collections.Counter(s for r in rs for s in r['diagnostics']['scripts'])
  other = collections.Counter(k for e in x for k in e['other_letters'])
  out = dict(
      n=n,
      correct=dict(primary=sum(r['primary']['correct'] for r in rs), strict=sum(r['secondary']['correct'] for r in rs),
                   turn_cut_primary=sum(r['turn_cut']['primary']['correct'] for r in rs),
                   turn_cut_strict=sum(r['turn_cut']['secondary']['correct'] for r in rs)),
      grader_disagreement=dict(primary_only=sum(r['primary']['correct'] and not r['secondary']['correct'] for r in rs),
                               strict_only=sum(r['secondary']['correct'] and not r['primary']['correct'] for r in rs)),
      extraction_failure=dict(primary=sum(e['extraction_failure'] for e in d),
                              strict_no_parse=sum(1 for r in rs if r['secondary']['parsed'] in (None, '[]') or r['secondary']['parse_error']),
                              turn_cut_primary=sum(r['turn_cut']['extraction_failure'] for r in rs)),
      truncated=sum(e['truncated'] for e in d), turn_cut_truncated=sum(r['turn_cut']['truncated'] for r in rs),
      stop=dict(collections.Counter(stop_kind(r) for r in rs)),
      length=dict(mean=round(statistics.fmean(lengths), 1), median=pct(lengths, 0.5), p90=pct(lengths, 0.9), p95=pct(lengths, 0.95),
                  max=max(lengths), total=sum(lengths),
                  stopped_median=pct([r['generated_tokens'] for r in rs if r['finish_reason'] != 'length'], 0.5)),
      format=dict(starts_with_think=sum(e['starts_with_think'] for e in x), has_think_open=sum(e['has_think_open'] for e in d),
                  has_think_close=sum(e['has_think_close'] for e in d),
                  think_open_without_close=sum(e['has_think_open'] and not e['has_think_close'] for e in d),
                  multiple_think_blocks=sum(e['think_open_count'] > 1 or e['think_close_count'] > 1 for e in x),
                  boxed_after_think=dict(collections.Counter(str(min(e['boxed_after_think'], 2)) if e['boxed_after_think'] is not None
                                                             else 'no </think>' for e in d)),
                  format_ok=sum(e['format_ok'] for e in d),
                  exact_training_form=sum(e['format_ok'] and xe['starts_with_think'] and xe['boxed_only_after_think'] for e, xe in zip(d, x)),
                  no_boxed_anywhere=sum(xe['boxed_total'] == 0 for xe in x)),
      repetition=sum(e['repetition'] for e in d), repetition_and_truncated=sum(e['repetition'] and e['truncated'] for e in d),
      language_mixing=sum(e['language_mixing'] for e in d), scripts=dict(langs),
      other_letter_scripts_rows=dict(collections.Counter(k for e in x for k in e['other_letters'].keys())),
      replacement_char=sum(e['replacement_char'] for e in x),
      stray_braces=sum(bool(e['stray_braces']) for e in d), double_close_after_box=sum(e['double_close_after_box'] for e in x),
      brace_imbalance_scored=sum(e['brace_balance_scored'] != 0 for e in x),
      fake_turn=sum(e['has_fake_turn'] for e in x),
      foreign_template_rows=sum(bool(e['foreign_template']) for e in x),
      foreign_template=dict(collections.Counter(t for e in x for t in e['foreign_template'])))
  out['correct_among_stopped'] = dict(
      stopped=sum(r['finish_reason'] != 'length' for r in rs),
      primary=sum(r['primary']['correct'] for r in rs if r['finish_reason'] != 'length'),
      strict=sum(r['secondary']['correct'] for r in rs if r['finish_reason'] != 'length'))
  out['correct_among_truncated'] = dict(
      truncated=sum(r['finish_reason'] == 'length' for r in rs),
      primary=sum(r['primary']['correct'] for r in rs if r['finish_reason'] == 'length'),
      strict=sum(r['secondary']['correct'] for r in rs if r['finish_reason'] == 'length'))
  del other
  return out


def by_source(rows):
  out = {}
  for s in SOURCES:
    sub = {k: r for k, r in rows.items() if r['id'].split(':')[0] == s}
    if not sub:
      out[s] = dict(n=0)
      continue
    rs = list(sub.values())
    out[s] = dict(n=len(rs), primary=sum(r['primary']['correct'] for r in rs), strict=sum(r['secondary']['correct'] for r in rs),
                  turn_cut_primary=sum(r['turn_cut']['primary']['correct'] for r in rs),
                  turn_cut_strict=sum(r['turn_cut']['secondary']['correct'] for r in rs),
                  truncated=sum(r['diagnostics']['truncated'] for r in rs),
                  extraction_failure=sum(r['diagnostics']['extraction_failure'] for r in rs),
                  format_ok=sum(r['diagnostics']['format_ok'] for r in rs),
                  median_tokens=pct([r['generated_tokens'] for r in rs], 0.5))
  return out


def paired(base, other):
  keys = sorted(set(base) & set(other))
  for k in keys:
    assert base[k]['id'] == other[k]['id'], f'index {k}: id mismatch {base[k]["id"]} vs {other[k]["id"]}'
  pick = {
      'primary': lambda r: r['primary']['correct'], 'strict': lambda r: r['secondary']['correct'],
      'turn_cut_primary': lambda r: r['turn_cut']['primary']['correct'], 'turn_cut_strict': lambda r: r['turn_cut']['secondary']['correct']}
  out = dict(n=len(keys), indexes=[keys[0], keys[-1]] if keys else None)
  for name, f in pick.items():
    out[name] = mcnemar({k: f(base[k]) for k in keys}, {k: f(other[k]) for k in keys})
  per_source = {}
  for s in SOURCES:
    ks = [k for k in keys if base[k]['id'].split(':')[0] == s]
    if ks:
      per_source[s] = {name: mcnemar({k: f(base[k]) for k in ks}, {k: f(other[k]) for k in ks}) for name, f in pick.items()}
  out['per_source'] = per_source
  bl = [base[k]['generated_tokens'] for k in keys]
  ol = [other[k]['generated_tokens'] for k in keys]
  out['length'] = dict(base_mean=round(statistics.fmean(bl), 1) if bl else None, other_mean=round(statistics.fmean(ol), 1) if ol else None,
                       mean_ratio=round(statistics.fmean(ol) / statistics.fmean(bl), 3) if bl and statistics.fmean(bl) else None,
                       other_longer=sum(o > b for b, o in zip(bl, ol)), other_shorter=sum(o < b for b, o in zip(bl, ol)))
  out['transitions'] = dict(
      gained_primary=[other[k]['id'] for k in keys if other[k]['primary']['correct'] and not base[k]['primary']['correct']],
      lost_primary=[other[k]['id'] for k in keys if base[k]['primary']['correct'] and not other[k]['primary']['correct']],
      gained_strict=[other[k]['id'] for k in keys if other[k]['secondary']['correct'] and not base[k]['secondary']['correct']],
      lost_strict=[other[k]['id'] for k in keys if base[k]['secondary']['correct'] and not other[k]['secondary']['correct']])
  return out


def excerpt(text, head=500, tail=500):
  if len(text) <= head + tail + 20:
    return text
  return text[:head] + f'\n[... {len(text) - head - tail} chars ...]\n' + text[-tail:]


def pick_samples(rows, per=4):
  rs = sorted(rows.values(), key=lambda r: r['index'])
  groups = collections.OrderedDict([
      ('correct (both graders)', [r for r in rs if r['primary']['correct'] and r['secondary']['correct']]),
      ('wrong, stopped', [r for r in rs if not r['primary']['correct'] and not r['secondary']['correct'] and r['finish_reason'] != 'length']),
      ('truncated at the budget', [r for r in rs if r['finish_reason'] == 'length']),
      ('grader disagreement', [r for r in rs if r['primary']['correct'] != r['secondary']['correct']]),
      ('turn-cut changes the score', [r for r in rs if (r['turn_cut']['primary']['correct'], r['turn_cut']['secondary']['correct'])
                                      != (r['primary']['correct'], r['secondary']['correct'])]),
  ])
  out = collections.OrderedDict()
  for name, g in groups.items():
    if len(g) <= per:
      out[name] = (len(g), g)
    else:  # spread over the index range, deterministic
      step = len(g) / per
      out[name] = (len(g), [g[int(i * step)] for i in range(per)])
  return out


def samples_md(label, rows, per):
  lines = [f'# {label}: sampled held-out rollouts', '',
           'Deterministic picks spread over the index range of each group. Text is the recorded completion (special tokens '
           'skipped); `text_with_special` is used only to mark fake turns. Head/tail excerpts only.', '']
  for name, (count, g) in pick_samples(rows, per).items():
    lines += [f'## {name} ({count} rows; showing {len(g)})', '']
    for r in g:
      e = extra(r)
      lines += [f'### {r["index"]} · `{r["id"]}` · gold `{r["gold"]}`', '',
                f'- {stop_kind(r)}, {r["generated_tokens"]} tokens; primary {r["primary"]["correct"]} → `{r["primary"]["normalized"]}` '
                f'({r["primary"]["method"]}); strict {r["secondary"]["correct"]} → `{r["secondary"]["parsed"]}`',
                f'- turn-cut: primary {r["turn_cut"]["primary"]["correct"]}, strict {r["turn_cut"]["secondary"]["correct"]} '
                f'(cut at {r["turn_cut"]["cut_at"]})',
                f'- format_ok {r["diagnostics"]["format_ok"]}, repetition {r["diagnostics"]["repetition"]}, scripts {r["diagnostics"]["scripts"]}, '
                f'stray_braces {r["diagnostics"]["stray_braces"]}, after </think>: `{e["tail_after_think"]}`', '',
                '```text', excerpt(r['text']).replace('```', "'''"), '```', '']
  return '\n'.join(lines)


def fmt(c, n):
  return f'{c}/{n} ({100 * c / n:.1f}%)' if n else f'{c}/0'


def tables_md(label, base_label, s, sb, src, srcb, pr):
  n, nb = s.get('n', 0), sb.get('n', 0)
  L = [f'## {label} vs {base_label} (held-out 445)', '']
  if not n:
    L += [f'No {label} held-out rows exist yet.', '']
  cols = [(label, s), (base_label, sb)] if n else [(base_label, sb)]
  hdr = '| Metric | ' + ' | '.join(c for c, _ in cols) + ' |'
  L += [hdr, '|---|' + '---:|' * len(cols)]

  def row(name, f):
    L.append(f'| {name} | ' + ' | '.join(f(x) if x.get('n') else '—' for _, x in cols) + ' |')

  row('Rows available', lambda x: f'{x["n"]}/445')
  row('Primary (answers.py), pre-registered', lambda x: fmt(x['correct']['primary'], x['n']))
  row('Strict (Math-Verify 0.9.0)', lambda x: fmt(x['correct']['strict'], x['n']))
  row('Turn-cut sensitivity, primary (post hoc, disclosed)', lambda x: fmt(x['correct']['turn_cut_primary'], x['n']))
  row('Turn-cut sensitivity, strict (post hoc, disclosed)', lambda x: fmt(x['correct']['turn_cut_strict'], x['n']))
  row('Primary-only / strict-only credit', lambda x: f'{x["grader_disagreement"]["primary_only"]} / {x["grader_disagreement"]["strict_only"]}')
  row('Extraction failure (answers.py finds no answer)', lambda x: fmt(x['extraction_failure']['primary'], x['n']))
  row('Strict parser finds nothing', lambda x: fmt(x['extraction_failure']['strict_no_parse'], x['n']))
  row('Truncated at 8,192 tokens', lambda x: fmt(x['truncated'], x['n']))
  row('Stop: `<turn|>` / `<eos>` / length', lambda x: f'{x["stop"].get("<turn|>", 0)} / {x["stop"].get("<eos>", 0)} / {x["stop"].get("length", 0)}')
  row('Correct among stopped (primary / strict)',
      lambda x: f'{x["correct_among_stopped"]["primary"]} / {x["correct_among_stopped"]["strict"]} of {x["correct_among_stopped"]["stopped"]}')
  row('Correct among truncated (primary / strict)',
      lambda x: f'{x["correct_among_truncated"]["primary"]} / {x["correct_among_truncated"]["strict"]} of {x["correct_among_truncated"]["truncated"]}')
  row('Tokens: mean / median / p90 / p95 / max',
      lambda x: f'{x["length"]["mean"]:.0f} / {x["length"]["median"]:.0f} / {x["length"]["p90"]:.0f} / {x["length"]["p95"]:.0f} / {x["length"]["max"]}')
  row('Median tokens of stopped rows', lambda x: f'{x["length"]["stopped_median"]}')
  row('Starts with `<think>`', lambda x: fmt(x['format']['starts_with_think'], x['n']))
  row('Has `</think>`', lambda x: fmt(x['format']['has_think_close'], x['n']))
  row('`<think>` opened, never closed', lambda x: fmt(x['format']['think_open_without_close'], x['n']))
  row('Boxed after `</think>`: 0 / 1 / 2+ / no `</think>`',
      lambda x: ' / '.join(str(x['format']['boxed_after_think'].get(k, 0)) for k in ('0', '1', '2', 'no </think>')))
  row('format_ok (manifest: think open+close, exactly one balanced box after)', lambda x: fmt(x['format']['format_ok'], x['n']))
  row('Exact training form (`<think>`…`</think>\\n\\boxed{…}` and nothing else)', lambda x: fmt(x['format']['exact_training_form'], x['n']))
  row('No `\\boxed` anywhere', lambda x: fmt(x['format']['no_boxed_anywhere'], x['n']))
  row('Repetition (manifest rule)', lambda x: fmt(x['repetition'], x['n']))
  row('Repetition and truncated', lambda x: fmt(x['repetition_and_truncated'], x['n']))
  row('Language mixing (Thai/CJK/Cyrillic/Arabic/Devanagari)', lambda x: fmt(x['language_mixing'], x['n']))
  row('Other non-Latin letters (rows, by script)', lambda x: ', '.join(f'{k} {v}' for k, v in sorted(x['other_letter_scripts_rows'].items())) or '0')
  row('Stray braces (manifest rule)', lambda x: fmt(x['stray_braces'], x['n']))
  row('`\\boxed{..}}` double close', lambda x: fmt(x['double_close_after_box'], x['n']))
  row('Unbalanced `{`/`}` in scored text', lambda x: fmt(x['brace_imbalance_scored'], x['n']))
  row('Fake `<|turn>` opened', lambda x: fmt(x['fake_turn'], x['n']))
  row('Other-family template tokens as text', lambda x: fmt(x['foreign_template_rows'], x['n']))
  L.append('')
  L += ['### Per source (primary / strict / turn-cut primary / turn-cut strict; truncated)', '',
        '| Source | ' + ' | '.join(c for c, _ in cols) + ' |', '|---|' + '---:|' * len(cols)]
  srcs = [(label, src), (base_label, srcb)] if n else [(base_label, srcb)]
  for so in SOURCES:
    cells = []
    for _, sd in srcs:
      v = sd.get(so, {})
      cells.append('—' if not v.get('n') else
                   f'{v["primary"]}/{v["n"]} · {v["strict"]} · {v["turn_cut_primary"]} · {v["turn_cut_strict"]}; trunc {v["truncated"]}')
    L.append(f'| {so} | ' + ' | '.join(cells) + ' |')
  L.append('')
  if pr and pr['n']:
    L += [f'### Paired with {base_label} on the same {pr["n"]} question ids (exact McNemar)', '',
          '| Scoring | base | ' + label + ' | base only (b) | ' + label + ' only (c) | both | neither | p (two-sided) |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in ('primary', 'strict', 'turn_cut_primary', 'turn_cut_strict'):
      m = pr[name]
      L.append(f'| {name} | {m["base_correct"]} | {m["other_correct"]} | {m["b_base_only"]} | {m["c_other_only"]} | {m["both"]} | '
               f'{m["neither"]} | {m["p_two_sided"]:.3g} |')
    L += ['', f'Length: mean {pr["length"]["other_mean"]} vs {pr["length"]["base_mean"]} tokens (ratio {pr["length"]["mean_ratio"]}); '
          f'{label} longer on {pr["length"]["other_longer"]}, shorter on {pr["length"]["other_shorter"]}.', '']
  return '\n'.join(L)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--label', default='sft-update618')
  ap.add_argument('--base', default='base-step0')
  ap.add_argument('--out', required=True)
  ap.add_argument('--samples', type=int, default=4)
  a = ap.parse_args()
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  rows, files, dup = load(a.label)
  base, bfiles, bdup = load(a.base)
  s, sb = summarize(rows), summarize(base)
  pr = paired(base, rows) if rows and base else None
  stats = dict(label=a.label, base=a.base, files={a.label: files, a.base: bfiles}, duplicates={a.label: dup, a.base: bdup},
               manifests={a.label: sorted({r['manifest_sha256'] for r in rows.values()}),
                          a.base: sorted({r['manifest_sha256'] for r in base.values()})},
               accelerators={a.label: dict(collections.Counter(f'{r["accelerator"]} x{r["decode_batch"]}' for r in rows.values())),
                             a.base: dict(collections.Counter(f'{r["accelerator"]} x{r["decode_batch"]}' for r in base.values()))},
               indexes={a.label: sorted(rows), a.base: sorted(base)},
               summary={a.label: s, a.base: sb}, by_source={a.label: by_source(rows), a.base: by_source(base)}, paired=pr,
               train_completion_tokens=TRAIN_COMPLETION_TOKENS)
  (out / 'stats.json').write_text(json.dumps(stats, indent=1))
  (out / 'tables.md').write_text(tables_md(a.label, a.base, s, sb, stats['by_source'][a.label], stats['by_source'][a.base], pr))
  if rows:
    (out / f'samples-{a.label}.md').write_text(samples_md(a.label, rows, a.samples))
  (out / f'samples-{a.base}.md').write_text(samples_md(a.base, base, a.samples))
  print(json.dumps(dict(label=a.label, rows=len(rows), base_rows=len(base), paired=pr['n'] if pr else 0, out=str(out)), indent=1))


if __name__ == '__main__':
  main()
