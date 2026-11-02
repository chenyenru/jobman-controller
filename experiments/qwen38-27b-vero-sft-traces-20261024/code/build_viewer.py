"""Build results/viewer.html: a self-contained trace viewer (user 2026-10-25: "i want a viewer").

Samples up to PER_SOURCE prompts per source (seeded) from the controller's job files (us-east5 jobs only: Europe job files stay in
Europe), with all 3 samples, Vero's verdict, the tolerant web-action verdict (aitw/mind2web), the number_list partial score, finish
reason and tokens. Reasoning is truncated to its head and tail; the final answer (after </think>) is shown in full.
2026-10-27 (user "score the distilled runs again and update the viewer.html"): verdicts come from results/rescore/<job>.json
(rescore.py) when present, and a banner shows distinct solved prompts per domain from results/rescore-summary.json.
"""
import gzip, html, json, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(HERE))
import partial_score  # noqa: E402
from web_action_lenient import match as web_match  # noqa: E402

PER_SOURCE = 25
GRID = [128, 256, 384, 512, 640, 768, 1024, 1280, 1536, 2048, 2560, 3072, 4096]  # manifest v3 image_side_grid
DISPLAY = 560  # px, longest side of the embedded preview JPEGs (labels show the true sizes)


def side(x):
  return min(GRID, key=lambda g: (abs(g - x), g))


def offsets():
  """(file, row) -> row offset within its config, from the metadata index (file-sorted, like the dataset viewer)."""
  idx, pos, out = (RUN / 'tmp' / 'vero600k-index.jsonl').read_text().splitlines(), {}, {}
  for line in idx:
    r = json.loads(line)
    cfg = r['file'].split('/')[0]
    out[(r['file'], r['row'])] = pos.get(cfg, 0)
    pos[cfg] = pos.get(cfg, 0) + 1
  return out


def fetch_images(item, off, cache):
  """Original image via the HF dataset viewer (pinned revision, id checked) + the runner's bucketed resize; preview JPEGs."""
  import base64, io, urllib.request
  from PIL import Image
  f = cache / f'{item["id"]}.json'
  if f.exists():
    return json.loads(f.read_text())
  cfg = item['file'].split('/')[0]
  url = (f'https://datasets-server.huggingface.co/rows?dataset=zlab-princeton/Vero-600k&config={cfg}&split=train'
         f'&offset={off[(item["file"], item["row"])]}&length=1')
  row = json.load(urllib.request.urlopen(url, timeout=60))['rows'][0]['row']
  assert row['id'] == item['id'], (row['id'], item['id'])
  assert 'a7ee5f0ecd80d91ef5fefebf7694ecc0d2c6c34a' in row['image']['src']
  raw = urllib.request.urlopen(row['image']['src'], timeout=60).read()
  im = Image.open(io.BytesIO(raw)).convert('RGB')
  size = (side(im.size[0]), side(im.size[1]))
  bucketed = im.resize(size, Image.LANCZOS) if size != im.size else im
  def preview(x):
    y = x.copy()
    y.thumbnail((DISPLAY, DISPLAY))
    b = io.BytesIO()
    y.save(b, format='JPEG', quality=78)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()
  rec = dict(orig=preview(im), orig_size=list(im.size), inp=preview(bucketed), inp_size=list(size))
  f.write_text(json.dumps(rec))
  return rec
HEAD, TAIL = 2500, 2500


def clip(t):
  return t if len(t) <= HEAD + TAIL + 200 else t[:HEAD] + f'\n\n… [{len(t) - HEAD - TAIL:,} characters omitted] …\n\n' + t[-TAIL:]


def _safe(fn, *a):
  import time, urllib.error
  for attempt in range(8):
    try:
      return fn(*a)
    except urllib.error.HTTPError as e:
      if e.code != 429 or attempt == 7:
        return dict(error=str(e)[:200])
      time.sleep(min(60, 5 * 2 ** attempt))  # HF dataset viewer rate limit: back off and retry
    except Exception as e:  # recorded in the page instead of aborting the build
      return dict(error=str(e)[:200])


def main():
  # pass 1 (light): (job file, line number) per source; pass 2 loads only the sampled lines (the full set does not fit in memory)
  files = sorted(f for f in (RUN / 'results' / 'jobs').glob('*.jsonl.gz') if not f.name.startswith(('topup-', 'pilot32k-')))
  by_src = {}
  for f in files:
    src = None
    for n, line in enumerate(gzip.open(f)):
      if src is None:
        src = json.loads(line)['file'].split('/')[0]
      by_src.setdefault(src, []).append((f, n))
  rng = random.Random(0)
  want = {}
  for src, locs in sorted(by_src.items()):
    for f, n in rng.sample(locs, min(PER_SOURCE, len(locs))):
      want.setdefault(f, set()).add(n)
  picked = {}
  for f, ns in want.items():
    rs_path = RUN / 'results' / 'rescore' / (f.name.removesuffix('.jsonl.gz') + '.json')
    rescored = json.loads(rs_path.read_text()) if rs_path.exists() else None
    for n, line in enumerate(gzip.open(f)):
      if n in ns:
        r = json.loads(line)
        if rescored:  # rescored verdicts (same scorer) replace the host's
          assert rescored[n]['id'] == r['id'], (f, n)
          for s, x in zip(r.get('samples') or [], rescored[n]['samples']):
            s.update(accuracy=x['accuracy'], format_ok=x['format_ok'], boxed=x['boxed'])
        picked.setdefault(r['file'].split('/')[0], []).append(r)
  items = []
  for src, rs in sorted(picked.items()):
    for r in rs:
      samples = []
      for s in r.get('samples') or []:
        think, sep, final = s['text'].partition('</think>')
        tol = None
        if r['reward_type'] == 'web_action':
          tol = bool(s['accuracy'] == 1.0 or (s['format_ok'] and web_match(s['boxed'], r['ground_truth'])))
        part = partial_score.number_list_partial(s, r['ground_truth']) if r['reward_type'] == 'number_list' else None
        samples.append(dict(vero=s['accuracy'] == 1.0, tolerant=tol, fmt=s['format_ok'], finish=s['finish_reason'], tokens=s['completion_tokens'],
                            boxed=s['boxed'], partial=part, think=clip(think), final=final.strip() if sep else '(no </think>: truncated)'))
      txt = r['prompt'][0]['content'][-1]['text']
      img = r['prompt'][0]['content'][0]
      items.append(dict(src=src, id=r['id'], rt=r['reward_type'], gt=r['ground_truth'], q=txt, img=f'{img.get("image_size")} (original {img.get("original_size")})',
                        samples=samples, file=r['file'], row=r['row']))
  # user 2026-10-25: "for the failed cases, can you show me the original image and the resized input image"
  import concurrent.futures
  off, cache = offsets(), RUN / 'tmp' / 'viewer-images'
  cache.mkdir(parents=True, exist_ok=True)
  failed = [i for i in items if not any(s['vero'] or s['tolerant'] is True for s in i['samples'])]
  with concurrent.futures.ThreadPoolExecutor(2) as ex:
    for it, res in zip(failed, ex.map(lambda it: _safe(fetch_images, it, off, cache), failed)):
      it['images'] = res
  print('images for', sum(1 for i in failed if i.get('images') and 'error' not in i['images']), 'of', len(failed), 'failed prompts')
  data = json.dumps(items, ensure_ascii=False).replace('</', '<\\/')
  srcs = sorted({i['src'] for i in items})
  page = TEMPLATE.replace('__DATA__', data).replace('__SOURCES__', ''.join(f'<option>{html.escape(s)}</option>' for s in srcs)).replace(
      '__N__', str(len(items)))
  sp = RUN / 'results' / 'rescore-summary.json'
  banner = ''
  if sp.exists():
    sm = json.loads(sp.read_text())
    parts = []
    for dom in ('chart_ocr', 'spatial_action'):
      d = sm['distinct_prompts_by_key'].get(dom, {})
      parts.append(f'{html.escape(dom)}: <b>{d.get("solved_vero", 0):,}</b> solved (Vero) / <b>{d.get("solved_vero_or_tolerant", 0):,}</b> (Vero or tolerant) '
                   f'of {d.get("distinct_prompts", 0):,} distinct prompts')
    eu = sm.get('europe_host_scored', {})
    banner = (' · '.join(parts) + f' · target 60,000 solved per domain · rescored {time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(sm["at"]))}; '
              f'plus {eu.get("jobs", 0)} Europe jobs ({eu.get("prompts", 0):,} prompts) scored on their hosts')
  page = page.replace('__BANNER__', banner)
  out = RUN / 'results' / 'viewer.html'
  out.write_text(page)
  print(out, len(items), 'prompts', f'{out.stat().st_size / 2**20:.1f} MB')


TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen3.8 Trace Viewer</title>
<style>
:root{--bg:#fbfaf7;--fg:#1f1d1a;--mut:#6b665e;--card:#fff;--line:#e5e1d8;--ok:#1e7a46;--bad:#b3261e;--warn:#9a6a00;--code:#f4f1ea}
@media (prefers-color-scheme:dark){:root{--bg:#161513;--fg:#ece8e1;--mut:#a39d93;--card:#1f1e1b;--line:#33302b;--ok:#5cc88a;--bad:#f2867e;--warn:#e0b44a;--code:#262420}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,system-ui,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 16px;z-index:2}
h1{font-size:16px;margin:0 0 8px}.ctl{display:flex;flex-wrap:wrap;gap:8px}.ctl select,.ctl input{padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
main{padding:12px 16px;max-width:1100px;margin:auto}.item{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;margin:10px 0}
.meta{color:var(--mut);font-size:12px}.q{white-space:pre-wrap;margin:6px 0}.gt{font-weight:600}
.s{border-top:1px dashed var(--line);margin-top:10px;padding-top:8px}.tag{display:inline-block;padding:1px 7px;border-radius:999px;font-size:12px;margin-right:4px;border:1px solid var(--line)}
.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}pre{white-space:pre-wrap;word-break:break-word;background:var(--code);padding:8px;border-radius:6px;max-height:420px;overflow:auto;font-size:12.5px}
details summary{cursor:pointer;color:var(--mut)}
.imgs{display:flex;flex-wrap:wrap;gap:12px;margin:8px 0}.imgs figure{margin:0;max-width:100%}.imgs img{max-width:min(560px,100%);border:1px solid var(--line);border-radius:6px;display:block}
.imgs figcaption{font-size:12px;color:var(--mut)}
</style></head><body>
<header><h1>Qwen3.8-27B teacher traces · Vero-600k (us-east5 jobs, sample of __N__ prompts)</h1><div class="meta" style="margin-bottom:6px">__BANNER__</div>
<div class="ctl"><select id="src"><option value="">all sources</option>__SOURCES__</select>
<select id="out"><option value="">any outcome</option><option value="correct">≥1 correct (Vero or tolerant)</option><option value="wrong">no correct sample</option><option value="trunc">has truncated sample</option><option value="nobox">has sample without boxed answer</option></select>
<input id="q" placeholder="search question / answer / id" size="34"><span id="count" class="meta"></span></div></header>
<main id="list"></main>
<script>
const D=__DATA__;const $=s=>document.querySelector(s);
function esc(t){return (t??'').toString().replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function good(s){return s.vero||s.tolerant===true}
function render(){const src=$('#src').value,out=$('#out').value,q=$('#q').value.toLowerCase();let n=0,h='';
for(const it of D){if(src&&it.src!==src)continue;
 if(out==='correct'&&!it.samples.some(good))continue; if(out==='wrong'&&it.samples.some(good))continue;
 if(out==='trunc'&&!it.samples.some(s=>s.finish==='length'))continue; if(out==='nobox'&&!it.samples.some(s=>!s.boxed))continue;
 if(q&&!(it.q+it.gt+it.id+it.samples.map(s=>s.boxed).join(' ')).toLowerCase().includes(q))continue;
 n++; h+=`<div class="item"><div class="meta">${esc(it.src)} · ${esc(it.rt)} · ${esc(it.id)} · image ${esc(it.img)}</div>
 <div class="q">${esc(it.q)}</div><div class="gt">ground truth: <code>${esc(it.gt)}</code></div>`;
 if(it.images&&!it.images.error){h+=`<div class="imgs"><figure><img src="${it.images.orig}" loading="lazy"><figcaption>original ${it.images.orig_size.join('×')}</figcaption></figure>
  <figure><img src="${it.images.inp}" loading="lazy"><figcaption>model input (bucketed) ${it.images.inp_size.join('×')}</figcaption></figure></div>`}
 else if(it.images&&it.images.error){h+=`<div class="meta warn">image fetch failed: ${esc(it.images.error)}</div>`}
 it.samples.forEach((s,i)=>{const tags=[`<span class="tag ${s.vero?'ok':'bad'}">Vero ${s.vero?'✓':'✗'}</span>`];
  if(s.tolerant!==null)tags.push(`<span class="tag ${s.tolerant?'ok':'bad'}">tolerant ${s.tolerant?'✓':'✗'}</span>`);
  if(s.partial)tags.push(`<span class="tag">partial ${s.partial.position_accuracy.toFixed(2)} (${esc(s.partial.source)})</span>`);
  tags.push(`<span class="tag ${s.finish==='length'?'warn':''}">${esc(s.finish)}</span><span class="tag">${s.tokens} tok</span><span class="tag ${s.fmt?'':'warn'}">format ${s.fmt?'ok':'✗'}</span>`);
  h+=`<div class="s"><div>sample ${i+1} ${tags.join('')}</div><div>boxed: <code>${esc(s.boxed)||'<span class=warn>(none)</span>'}</code></div>
  <details><summary>reasoning (${s.think.length.toLocaleString()} chars shown)</summary><pre>${esc(s.think)}</pre></details>
  <div class="meta">final answer</div><pre>${esc(s.final)}</pre></div>`});
 h+='</div>';if(n>=150)break;}
$('#list').innerHTML=h||'<p class="meta">no matches</p>';$('#count').textContent=n>=150?'showing first 150 matches':`${n} prompts`;}
['#src','#out'].forEach(s=>$(s).onchange=render);$('#q').oninput=render;render();
</script></body></html>"""

if __name__ == '__main__':
  main()
