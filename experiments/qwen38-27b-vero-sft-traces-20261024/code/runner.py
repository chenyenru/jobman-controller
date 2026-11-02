"""Host runner: one vLLM-on-TPU engine for the Qwen3.8-27B teacher on this host's chips; generates SFT traces for Vero-600k rows.

Prompt (user 2026-10-24: "use qwen3.8-27b's official one" -> chose "No system + boxed suffix"): no system message (the
model's chat template defaults: thinking on, reasoning effort xhigh, which the template injects as its own system line);
one user turn [image, text], text = the row's question with its "<image>" marker removed + "\n" + SUFFIX, where SUFFIX is
the only prompt Qwen publishes (model card, MathVision): "Please reason step by step, and put your final answer within
\\boxed{}." The stored SFT/RL prompt is that user turn alone (the template's effort line is teacher-side only).
Sampling: the model card's thinking-mode settings, n=3 per prompt; engine seed only (tpu-inference has no per-request seeds).

Jobs: <root>/jobs/<seq>.json {job_id, lease, file, rows, ids}. Each shard is downloaded from Hugging Face once per host
(pinned revision) into a size-capped local cache. For each job: <root>/out/<seq>.jsonl.gz (one record per prompt, scored
on the host with Vero's reward matchers) then <root>/out/<seq>.json (summary: sha256, lease, counts).
"""
import base64
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback

TASK = json.loads(Path(os.environ['EVAL_TASK']).read_text())
ROOT = Path(TASK['root'])
JOBS, OUT = ROOT / 'jobs', ROOT / 'out'
PROGRESS = ROOT / 'progress.json'
CACHE = Path(TASK['shard_cache'])
sys.path.insert(0, TASK['src'])
import trace_score  # noqa: E402  pylint: disable=wrong-import-position


def atomic(path, value):
  tmp = path.with_name('.' + path.name + '.tmp')
  tmp.write_text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
  tmp.replace(path)


def progress(**kw):
  atomic(PROGRESS, dict(at=time.time(), worker=TASK['worker'], session=TASK['session'], **kw))


def shard_path(rel, keep):
  """Local copy of one pinned shard; evicts the least recently used shards not in `keep` above the cache cap."""
  from huggingface_hub import constants, hf_hub_download
  constants.HF_HUB_OFFLINE = False  # vLLM/transformers may switch the hub offline for the local model dir; shards are fetched online
  CACHE.mkdir(parents=True, exist_ok=True)
  local = CACHE / rel
  if not local.exists():
    p = hf_hub_download(TASK['dataset_repo'], rel, repo_type='dataset', revision=TASK['dataset_revision'], local_dir=str(CACHE))
    assert Path(p) == local, (p, local)
  os.utime(local)
  files = sorted((f for f in CACHE.rglob('*.parquet')), key=lambda f: f.stat().st_mtime)
  total = sum(f.stat().st_size for f in files)
  for f in files:
    if total <= TASK['shard_cache_bytes']:
      break
    if str(f.relative_to(CACHE)) not in keep:
      total -= f.stat().st_size
      f.unlink()
  return local


def load_rows(rel, rows, ids, keep):
  import pyarrow.parquet as pq
  t = pq.read_table(shard_path(rel, keep))
  out = []
  for r, want in zip(rows, ids):
    rec = t.slice(r, 1).to_pylist()[0]
    assert rec['id'] == want, (rel, r, rec['id'], want)
    out.append(rec)
  return out


def bucket_side(x):
  """Nearest value of the manifest's side grid (ties go to the smaller value)."""
  grid = TASK['image_side_grid']
  return min(grid, key=lambda g: (abs(g - x), g))


def bucket_image(raw):
  """Manifest v3 (user 2026-10-25 "Bucket sizes + cache all"): every image is resized, each side independently, to the nearest
  value of image_side_grid (PIL RGB, LANCZOS), then PNG-encoded. Bounds the vision encoder to len(grid)**2 shapes (it is
  compiled per image size on this TPU path). The stored SFT/RL prompt uses this same image; the SFT builder applies the
  identical rule to the original Vero bytes (original sha256 recorded)."""
  from PIL import Image
  im = Image.open(io.BytesIO(raw)).convert('RGB')
  size = (bucket_side(im.size[0]), bucket_side(im.size[1]))
  out = im.resize(size, Image.LANCZOS) if size != im.size else im
  buf = io.BytesIO()
  out.save(buf, format='PNG')
  return buf.getvalue(), list(im.size), list(size)


def user_turn(rec):
  """The stored prompt: (content parts for vLLM, text-only copy, image record)."""
  contents = [c for role, c in zip(rec['prompt']['role'], rec['prompt']['content']) if role == 'user']
  assert len(contents) == 1 and contents[0].count('<image>') == 1, rec['id']
  question = contents[0].replace('<image>', '', 1).strip()
  text = question + TASK['suffix_separator'] + TASK['suffix']
  png, orig_size, size = bucket_image(rec['image']['bytes'])
  parts = [{'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{base64.b64encode(png).decode()}'}}, {'type': 'text', 'text': text}]
  img = dict(type='image', image_sha256=hashlib.sha256(png).hexdigest(), image_size=size, original_sha256=hashlib.sha256(rec['image']['bytes']).hexdigest(),
             original_size=orig_size, resize='nearest side in image_side_grid, LANCZOS, RGB PNG')
  return parts, text, img


def build_engine():
  if TASK.get('backend') == 'torchtpu':  # manifest v4: vllm-torchtpu runs its own TP worker processes; no JAX in this process
    from vllm import LLM
    e = TASK['engine']
    return LLM(model=TASK['model_dir'], tensor_parallel_size=TASK['tensor_parallel_size'], gpu_memory_utilization=e['hbm_utilization'],
               trust_remote_code=False, disable_log_stats=True, max_model_len=e['max_model_len'], max_num_batched_tokens=e['max_num_batched_tokens'],
               max_num_seqs=e['max_num_seqs'], seed=e['seed'], enable_prefix_caching=True)
  import jax
  from vllm import LLM
  local = [d.id for d in jax.local_devices()]
  tp = TASK['tensor_parallel_size']
  assert len(local) >= tp, (local, tp)
  e = TASK['engine']
  return LLM(model=TASK['model_dir'], tensor_parallel_size=tp, gpu_memory_utilization=e['hbm_utilization'], trust_remote_code=False,
             disable_log_stats=True, max_model_len=e['max_model_len'], max_num_batched_tokens=e['max_num_batched_tokens'],
             max_num_seqs=e['max_num_seqs'], seed=e['seed'], enable_prefix_caching=True,
             additional_config={'sharding': {'sharding_strategy': {'expert_parallelism': 1, 'device_indexes': local[:tp],
                                                                   'enable_dp_attention': False}}})


def params_for(rec_id, job=None):
  from vllm import SamplingParams
  s = TASK['sampling']  # no per-request seed: tpu-inference rejects it ("JAX does not support per-request seed"); engine seed only
  job = job or {}  # top-up / pilot jobs override the sample count and budget (manifest v5)
  return SamplingParams(n=job.get('n') or s['n'], max_tokens=job.get('max_new_tokens') or s['max_new_tokens'], temperature=s['temperature'],
                        top_p=s['top_p'], top_k=s['top_k'],
                        min_p=s['min_p'], presence_penalty=s['presence_penalty'], repetition_penalty=s['repetition_penalty'])


def generate(llm, msgs, params):
  """One continuous-batched call; if the batch is rejected (e.g. one prompt longer than max_model_len), per prompt."""
  try:
    return llm.chat(messages=msgs, sampling_params=params, use_tqdm=False), {}
  except ValueError as e:
    outs, errors = [], {}
    for i, (m, p) in enumerate(zip(msgs, params)):
      try:
        outs.append(llm.chat(messages=[m], sampling_params=[p], use_tqdm=False)[0])
      except ValueError as e1:  # recorded, never silently dropped
        outs.append(None)
        errors[i] = str(e1)[:500]
    print(f'BATCH_FALLBACK {str(e)[:200]} -> {len(errors)} prompt errors', flush=True)
    return outs, errors


def upload(job, seq):
  """Create-once copy of out/<seq>.jsonl.gz in this slice's region bucket; returns its uri."""
  import subprocess
  uri = f'{TASK["output_prefix"]}/{job["job_id"]}.jsonl.gz'
  put = lambda u: subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0', str(OUT / f'{seq}.jsonl.gz'), u], capture_output=True, text=True, timeout=900)
  up = put(uri)
  if up.returncode and ('412' in up.stderr or 'condition' in up.stderr.lower()):
    # An earlier, uncollected attempt of this job already created the deterministic name (gcloud says "pre-conditions", which the
    # old 'precondition' check missed, so the job failed on every retry). Keep this attempt create-once under its lease instead,
    # so the summary's sha256 and counts describe the object at uri.
    uri = f'{TASK["output_prefix"]}/{job["job_id"]}.{job["lease"]}.jsonl.gz'
    up = put(uri)
  if up.returncode:
    raise RuntimeError(f'regional upload of {job["job_id"]} failed: {up.stderr[-300:]}')
  return uri


def run_judge(llm, job, seq, keep):
  """Manifest v8 judge job: audit tags (judge.py) for the correct traces of one collected job. The source file is read from this
  slice's own region bucket (the dispatcher only sends a judge job to a slice in its source's region); only the summary crosses."""
  import subprocess
  import judge
  import web_action_lenient
  from vllm import SamplingParams
  vero = trace_score.vero
  raw = subprocess.run(['gcloud', 'storage', 'cat', job['uri']], capture_output=True, timeout=900, check=True).stdout
  if hashlib.sha256(raw).hexdigest() != job['source_sha256']:
    raise RuntimeError(f'{job["uri"]}: sha256 differs from the collected summary')
  src = [json.loads(x) for x in gzip.decompress(raw).splitlines()]
  assert [r['id'] for r in src] == job['ids'], 'source ids differ from the job'
  rows = load_rows(job['file'], job['rows'], job['ids'], keep)
  tok = llm.get_tokenizer()
  s = TASK['sampling']
  params = SamplingParams(n=1, max_tokens=judge.JUDGE_MAX_TOKENS, temperature=s['temperature'], top_p=s['top_p'], top_k=s['top_k'], min_p=s['min_p'])
  out, msgs, where = [], [], []
  for r, row in zip(src, rows):
    extra = dict(row['extra_info'] or {})
    rec = dict(id=r['id'], source_job_id=job['source_job_id'], config=job['config'], reward_type=r.get('reward_type'), det=[], judged=[])
    out.append(rec)
    parts, text, _ = user_turn(row)
    question = text[:-len(TASK['suffix'])].strip() if text.endswith(TASK['suffix']) else text
    budget = TASK['engine']['max_model_len'] - (r.get('prompt_tokens') or 2048) - judge.JUDGE_OVERHEAD_TOKENS - judge.JUDGE_MAX_TOKENS - 256
    for i, sm in enumerate(r.get('samples') or []):
      strict = sm['accuracy'] == 1.0
      tol = (not strict and r.get('reward_type') == 'web_action' and sm['format_ok'] and web_action_lenient.match(sm['boxed'], r['ground_truth']))
      if not (strict or tol):
        continue
      rec['det'].append(dict(sample=i, tolerant=bool(tol), **judge.det_conclusion(sm['text'], r['ground_truth'], extra, vero, web_action_lenient)))
      if sm['finish_reason'] != 'stop' or not sm['format_ok'] or len(rec['judged']) >= judge.JUDGE_PER_PROMPT:
        continue
      reasoning, final = judge.split_trace(sm['text'])
      reasoning, omitted = judge.elide(reasoning, tok, max(budget, 1024))
      rec['judged'].append(dict(sample=i, tolerant=bool(tol), elided=omitted))
      msgs.append([{'role': 'user', 'content': [parts[0], {'type': 'text', 'text': judge.prompt_text(question, r['ground_truth'], reasoning, final)}]}])
      where.append((rec, len(rec['judged']) - 1, sm['text']))
  t0 = time.time()
  gen_tokens, errors = 0, {}
  if msgs:
    try:
      outs = llm.chat(messages=msgs, sampling_params=[params] * len(msgs), use_tqdm=False, chat_template_kwargs={'reasoning_effort': judge.JUDGE_EFFORT})
    except ValueError as e:  # one over-long prompt rejects the batch: per prompt, errors recorded
      print(f'BATCH_FALLBACK {str(e)[:200]}', flush=True)
      outs = []
      for i, m in enumerate(msgs):
        try:
          outs.append(llm.chat(messages=[m], sampling_params=[params], use_tqdm=False, chat_template_kwargs={'reasoning_effort': judge.JUDGE_EFFORT})[0])
        except ValueError as e1:
          outs.append(None)
          errors[i] = str(e1)[:500]
    for i, ((rec, k, trace), o) in enumerate(zip(where, outs)):
      j = rec['judged'][k]
      if o is None:
        j.update(error=errors.get(i), verdict=dict(parse_ok=False))
        continue
      c = o.outputs[0]
      gen_tokens += len(c.token_ids)
      j.update(prompt_tokens=len(o.prompt_token_ids or []), judge_tokens=len(c.token_ids), finish_reason=c.finish_reason, output=c.text,
               verdict=judge.parse(c.text, trace))
  dt = time.time() - t0
  body = gzip.compress(('\n'.join(json.dumps(x, ensure_ascii=False) for x in out) + '\n').encode(), mtime=0)
  (OUT / f'{seq}.jsonl.gz.tmp').write_bytes(body)
  (OUT / f'{seq}.jsonl.gz.tmp').replace(OUT / f'{seq}.jsonl.gz')
  uri = upload(job, seq) if TASK.get('output_prefix') else None
  agg = judge.aggregate(out, job['category'], job['config'])
  atomic(OUT / f'{seq}.json', dict(seq=seq, job_id=job['job_id'], lease=job['lease'], kind='judge', prompts=len(out), sha256=hashlib.sha256(body).hexdigest(),
                                    ids=[x['id'] for x in out], seconds=dt, generated_tokens=gen_tokens, samples=len(msgs), agg=agg, uri=uri,
                                    correct=agg['all']['judged'] - agg['all']['parse_fail'], errors=len(errors), finished_at=time.time()))
  return dt, gen_tokens


def run_job(llm, job, seq, keep):
  if job.get('kind') == 'judge':
    return run_judge(llm, job, seq, keep)
  recs = load_rows(job['file'], job['rows'], job['ids'], keep)
  turns = [user_turn(r) for r in recs]
  msgs = [[{'role': 'user', 'content': t[0]}] for t in turns]
  params = [params_for(r['id'], job) for r in recs]
  t0 = time.time()
  outs, errors = generate(llm, msgs, params)
  dt = time.time() - t0
  lines, gen_tokens, correct = [], 0, 0
  for i, (rec, (parts, text, img), o) in enumerate(zip(recs, turns, outs)):
    extra = dict(rec['extra_info'] or {})
    base = dict(id=rec['id'], file=job['file'], row=job['rows'][i], data_source=rec['data_source'], reward_type=extra.get('reward_type'),
                tolerance=extra.get('tolerance'), ground_truth=rec['reward_model']['ground_truth'],
                prompt=[{'role': 'user', 'content': [img, {'type': 'text', 'text': text}]}])
    if o is None:
      base.update(error=errors.get(i, 'no output'), samples=[])
    else:
      base['prompt_tokens'] = len(o.prompt_token_ids or [])
      if job.get('keep_prompt'):
        base['rendered_prompt'] = o.prompt
      samples = []
      for c in o.outputs:
        gen_tokens += len(c.token_ids)
        sc = trace_score.score(c.text, base['ground_truth'], extra)
        correct += sc['accuracy'] == 1.0
        samples.append(dict(text=c.text, target='<think>\n' + c.text, finish_reason=c.finish_reason, completion_tokens=len(c.token_ids), **sc))
      base['samples'] = samples
    lines.append(json.dumps(base, ensure_ascii=False))
  body = gzip.compress(('\n'.join(lines) + '\n').encode(), mtime=0)
  (OUT / f'{seq}.jsonl.gz.tmp').write_bytes(body)
  (OUT / f'{seq}.jsonl.gz.tmp').replace(OUT / f'{seq}.jsonl.gz')
  digest = hashlib.sha256(body).hexdigest()
  import partial_score  # per-job aggregates + number_list partial scores travel in the (small) summary
  agg, prows, ptot = partial_score.job_aggregates([json.loads(x) for x in lines], job['category'], job['config'])
  uri = None
  if TASK.get('output_prefix'):  # user 2026-10-25 "for the europe ones, let europe tpu do it": the file stays in this region's bucket
    import subprocess
    uri = upload(job, seq)
    if prows:
      ppath = OUT / f'{seq}.partial.json'
      ppath.write_text(json.dumps(dict(rule=partial_score.__doc__, rows=prows)))
      subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0', str(ppath), uri.replace('.jsonl.gz', '.partial.json')], capture_output=True, timeout=300)
  atomic(OUT / f'{seq}.json', dict(seq=seq, job_id=job['job_id'], lease=job['lease'], prompts=len(lines), sha256=digest, ids=[json.loads(x)['id'] for x in lines],
                                    seconds=dt, generated_tokens=gen_tokens, samples=sum(len(o.outputs) for o in outs if o), agg=agg, partial_total=ptot,
                                    uri=uri, correct=correct, errors=len(errors), finished_at=time.time()))
  return dt, gen_tokens


def main():
  JOBS.mkdir(parents=True, exist_ok=True)
  OUT.mkdir(parents=True, exist_ok=True)
  progress(phase='LOADING_ENGINE')
  t0 = time.time()
  llm = build_engine()
  load_s = time.time() - t0
  print(f'ENGINE_READY {load_s:.0f}s', flush=True)
  done = sum(1 for _ in OUT.glob('*.json'))
  progress(phase='READY', jobs_done=done, engine_load_seconds=load_s)
  while True:
    pending = sorted(p for p in JOBS.glob('*.json') if not (OUT / p.name).exists())
    if not pending:
      if (JOBS / 'STOP').exists():
        progress(phase='STOPPED', jobs_done=done, engine_load_seconds=load_s)
        return 0
      progress(phase='IDLE', jobs_done=done, engine_load_seconds=load_s)
      time.sleep(5)
      continue
    p = pending[0]
    job = json.loads(p.read_text())
    keep = {json.loads(q.read_text())['file'] for q in pending}
    progress(phase='GENERATING', job=job['job_id'], seq=p.stem, jobs_done=done, job_started=time.time(), engine_load_seconds=load_s)
    dt, toks = run_job(llm, job, p.stem, keep)
    done += 1
    print(f'JOB_DONE {p.stem} {job["job_id"]} prompts={len(job["rows"])} {dt:.0f}s {toks} tokens {toks / max(dt, 1e-9):.0f} tok/s', flush=True)
    progress(phase='IDLE', jobs_done=done, last_job=job['job_id'], last_tok_s=toks / max(dt, 1e-9), engine_load_seconds=load_s)


if __name__ == '__main__':
  try:
    sys.exit(main())
  except Exception:  # pylint: disable=broad-except
    traceback.print_exc()
    try:
      progress(phase='FAILED', error=traceback.format_exc()[-2000:])
    except Exception:  # pylint: disable=broad-except
      pass
    sys.exit(1)
