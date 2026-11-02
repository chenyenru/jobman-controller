import ast, gzip, glob, json, collections

def parse_action(s):
  """Tolerant: strip a quoted/escaped JSON string layer, then JSON or Python-literal dict; normalize None/null/'None'/missing."""
  s = (s or '').strip()
  for _ in range(3):
    if len(s) >= 2 and s[0] == s[-1] == '"':
      try:
        s = json.loads(s)
        continue
      except Exception:
        s = s[1:-1].replace('\\"', '"')
    break
  obj = None
  for loader in (json.loads, ast.literal_eval, lambda t: json.loads(t.replace('None', 'null'))):
    try:
      obj = loader(s)
      break
    except Exception:
      pass
  if not isinstance(obj, dict):
    return None
  a = {str(k).upper(): v for k, v in obj.items()}
  act = str(a.get('ACTION', '')).strip().upper()
  mark = a.get('MARK', None)
  try:
    mark = int(mark) if mark not in (None, 'None', '') else None
  except Exception:
    mark = None
  val = a.get('VALUE', None)
  val = None if val in (None, 'None', 'none', 'null', '') else str(val).strip().lower()
  return act, mark, val

def match(pred, gt):
  p, g = parse_action(pred), parse_action(gt)
  if not p or not g:
    return False
  pa, pm, pv = p; ga, gm, gv = g
  if pa != ga:
    return False
  if gm is not None and gm >= 0 and pm != gm:   # MARK -1 / absent means "no element" (e.g. SELECT COMPLETE)
    return False
  return pv == gv

if __name__ == '__main__':
  tot = collections.Counter()
  for f in glob.glob('results/jobs/*magma*.jsonl.gz'):
    for l in gzip.open(f):
      r = json.loads(l); cfg = r['file'].split('/')[0]
      for s in r['samples']:
        tot[(cfg, 'n')] += 1
        tot[(cfg, 'vero')] += s['accuracy'] == 1.0
        ok = s['accuracy'] == 1.0 or (s['format_ok'] and match(s['boxed'], r['ground_truth']))
        tot[(cfg, 'lenient')] += ok
      tot[(cfg, 'prompts')] += 1
      tot[(cfg, 'any_vero')] += any(s['accuracy'] == 1.0 for s in r['samples'])
      tot[(cfg, 'any_lenient')] += any(s['accuracy'] == 1.0 or (s['format_ok'] and match(s['boxed'], r['ground_truth'])) for s in r['samples'])
  for cfg in sorted({k[0] for k in tot}):
    n, p = tot[(cfg, 'n')], tot[(cfg, 'prompts')]
    print(f'{cfg}: samples {n}: Vero {tot[(cfg,"vero")]/n:.1%} -> lenient {tot[(cfg,"lenient")]/n:.1%} | prompts {p}: >=1 correct Vero {tot[(cfg,"any_vero")]/p:.1%} -> lenient {tot[(cfg,"any_lenient")]/p:.1%}')
