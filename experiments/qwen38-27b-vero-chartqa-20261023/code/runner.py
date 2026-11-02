"""Host runner: one vLLM-on-TPU engine for Qwen3.8-27B on this host's chips, serving ChartQA jobs (Vero chartqa_reasoning).

Reproduces the request path of tpu-vero-eval lmms_eval/models/simple/vllm_tpu.py (copied under vero/reference/):
  - image: dataset image .convert("RGB") (chartqa_doc_to_visual), copied, no resize (Qwen3.8 is not a qwen2/2.5-VL name),
    PNG, base64 data URL; vLLM's processor applies the model's own smart resize;
  - message: no system prompt; one user turn [image_url, text]; text = pre_prompt "" + question + post_prompt "";
  - chat template: the model's own, default kwargs (thinking on, reasoning effort default);
  - SamplingParams(n=1, max_tokens=16384, temperature=0.6, top_p=0.95, presence_penalty=0.0, top_k=-1); engine seed=1;
  - engine: max_model_len 16384, max_num_batched_tokens 16384, max_num_seqs 16, hbm 0.85, prefix caching off,
    sharding device_indexes = this host's local chips.

Jobs: the supervisor writes <root>/jobs/<seq>.json {job_id, lease, indexes}. For each, in seq order, this writes
<root>/out/<seq>.jsonl (one row per index) and then <root>/out/<seq>.json (summary with the jsonl sha256 and lease).
<root>/jobs/STOP ends the loop. Progress heartbeat: <root>/progress.json.
"""
import base64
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


def atomic(path, value):
  tmp = path.with_name('.' + path.name + '.tmp')
  tmp.write_text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
  tmp.replace(path)


def progress(**kw):
  rec = dict(at=time.time(), worker=TASK['worker'], session=TASK['session'], **kw)
  atomic(PROGRESS, rec)


def load_dataset():
  import pyarrow.parquet as pq
  path = Path(TASK['dataset_parquet'])
  digest = hashlib.sha256(path.read_bytes()).hexdigest()
  assert digest == TASK['dataset_sha256'], f'dataset parquet sha256 {digest} != manifest'
  t = pq.read_table(path)
  rows = t.to_pylist()
  assert len(rows) == TASK['dataset_rows'], len(rows)
  return rows


def image_b64(row):
  from PIL import Image
  img = row['image']
  im = Image.open(io.BytesIO(img['bytes']))
  im = im.convert('RGB')          # chartqa_doc_to_visual
  im = im.copy()                  # encode_image: image.copy(); no _maybe_resize_image (min_image_pixels path off), no max pixels
  buf = io.BytesIO()
  im.save(buf, format='PNG')
  return base64.b64encode(buf.getvalue()).decode('utf-8'), list(im.size)


def messages_for(row):
  b64, size = image_b64(row)
  text = TASK['pre_prompt'] + row['question'] + TASK['post_prompt']   # chartqa_doc_to_text
  content = [{'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{b64}'}}, {'type': 'text', 'text': text}]
  return [{'role': 'user', 'content': content}], text, size


def build_engine():
  import jax
  from vllm import LLM
  local = [d.id for d in jax.local_devices()]
  tp = TASK['tensor_parallel_size']
  assert len(local) >= tp, (local, tp)
  e = TASK['engine']
  llm = LLM(model=TASK['model_dir'], tensor_parallel_size=tp, gpu_memory_utilization=e['hbm_utilization'], trust_remote_code=False,
            disable_log_stats=True, max_model_len=e['max_model_len'], max_num_batched_tokens=e['max_num_batched_tokens'],
            max_num_seqs=e['max_num_seqs'], seed=e['seed'], enable_prefix_caching=False,
            additional_config={'sharding': {'sharding_strategy': {'expert_parallelism': 1, 'device_indexes': local[:tp],
                                                                  'enable_dp_attention': False}}})
  return llm


def run_job(llm, rows, job, seq):
  from vllm import SamplingParams
  s = TASK['sampling']
  msgs, texts, sizes = [], [], []
  for i in job['indexes']:
    m, t, z = messages_for(rows[i])
    msgs.append(m)
    texts.append(t)
    sizes.append(z)
  params = [SamplingParams(n=1, max_tokens=s['max_new_tokens'], temperature=s['temperature'], top_p=s['top_p'],
                           presence_penalty=s['presence_penalty'], top_k=s['top_k']) for _ in msgs]
  t0 = time.time()
  outs = llm.chat(messages=msgs, sampling_params=params, use_tqdm=False)
  dt = time.time() - t0
  assert len(outs) == len(msgs)
  lines, gen_tokens = [], 0
  for i, text, size, o in zip(job['indexes'], texts, sizes, outs):
    assert len(o.outputs) == 1
    c = o.outputs[0]
    gen_tokens += len(c.token_ids)
    rec = dict(index=i, question=rows[i]['question'], answer=rows[i]['answer'], type=rows[i]['type'], prompt_text=text,
               image_size=size, response=c.text, finish_reason=c.finish_reason, stop_reason=c.stop_reason,
               completion_tokens=len(c.token_ids), prompt_tokens=len(o.prompt_token_ids or []))
    if job.get('keep_prompt'):
      rec['rendered_prompt'] = o.prompt  # chat-template rendering with image placeholders (inspection job)
    lines.append(json.dumps(rec, ensure_ascii=False))
  body = ('\n'.join(lines) + '\n').encode()
  (OUT / f'{seq}.jsonl.tmp').write_bytes(body)
  (OUT / f'{seq}.jsonl.tmp').replace(OUT / f'{seq}.jsonl')
  atomic(OUT / f'{seq}.json', dict(seq=seq, job_id=job['job_id'], lease=job['lease'], rows=len(lines), sha256=hashlib.sha256(body).hexdigest(),
                                    seconds=dt, generated_tokens=gen_tokens, finished_at=time.time()))
  return dt, gen_tokens


def main():
  JOBS.mkdir(parents=True, exist_ok=True)
  OUT.mkdir(parents=True, exist_ok=True)
  progress(phase='LOADING_DATA')
  rows = load_dataset()
  progress(phase='LOADING_ENGINE')
  t0 = time.time()
  llm = build_engine()
  print(f'ENGINE_READY {time.time() - t0:.0f}s', flush=True)
  done = sum(1 for _ in OUT.glob('*.json'))
  progress(phase='READY', jobs_done=done, engine_load_seconds=time.time() - t0)
  while True:
    pending = sorted(p for p in JOBS.glob('*.json') if not (OUT / p.name).exists())
    if not pending:
      if (JOBS / 'STOP').exists():
        progress(phase='STOPPED', jobs_done=done)
        print('STOP', flush=True)
        return 0
      progress(phase='IDLE', jobs_done=done)
      time.sleep(5)
      continue
    p = pending[0]
    job = json.loads(p.read_text())
    progress(phase='GENERATING', job=job['job_id'], seq=p.stem, jobs_done=done, job_started=time.time())
    dt, toks = run_job(llm, rows, job, p.stem)
    done += 1
    print(f'JOB_DONE {p.stem} {job["job_id"]} rows={len(job["indexes"])} {dt:.0f}s {toks} tokens {toks / max(dt, 1e-9):.0f} tok/s', flush=True)
    progress(phase='IDLE', jobs_done=done, last_job=job['job_id'], last_tok_s=toks / max(dt, 1e-9))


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
