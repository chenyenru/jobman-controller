"""Host runner: one vLLM-on-TPU engine for the pre-trained Gemma-4-E4B (non-instruction-tuned) on this host's chips; AIME 2026 (no tools).

User 2026-10-26: "now try to do the same aime 2026 no tools evaluation on gemma-4-e4b (non instruction tuned version)" ->
"Run zero-shot + IT template". Same problems, samples, sampling, budget and scorer as gemma4-e4b-it-aime26-repro-20261025;
two prompt variants per job (manifest.json protocol.variants):
  chat:       the IT model's chat template (pinned copy it_chat_template.jinja) with enable_thinking=True, rendered exactly as the
              IT run; stops at the IT run's end tokens (<eos>, <turn|>, <|tool_response>).
  completion: plain text, no chat tokens: <bos> + instruction + "\n\n" + problem + "\nSolution:"; stops at <eos> or "\nProblem:".
Decoded with special tokens kept. Score: last balanced \\boxed{} integer of the final answer (text after the last <channel|>,
else the whole text) with aime_score.py.

Jobs: <root>/jobs/<seq>.json {job_id, lease, variant, problems: [{problem_idx, answer, problem}], n}.
"""
import gzip
import hashlib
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
sys.path.insert(0, TASK['src'])
import aime_score  # noqa: E402  pylint: disable=wrong-import-position

THOUGHT_OPEN, THOUGHT_CLOSE = '<|channel>', '<channel|>'


def atomic(path, value):
  tmp = path.with_name('.' + path.name + '.tmp')
  tmp.write_text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
  tmp.replace(path)


def progress(**kw):
  atomic(PROGRESS, dict(at=time.time(), worker=TASK['worker'], session=TASK['session'], **kw))


def build_engine():
  from vllm import LLM
  e = TASK['engine']
  return LLM(model=TASK['model_dir'], tensor_parallel_size=TASK['tensor_parallel_size'], gpu_memory_utilization=e['hbm_utilization'],
             trust_remote_code=False, disable_log_stats=True, max_model_len=e['max_model_len'], max_num_batched_tokens=e['max_num_batched_tokens'],
             max_num_seqs=e['max_num_seqs'], seed=e['seed'], enable_prefix_caching=True, limit_mm_per_prompt={'image': 0, 'audio': 0})


def user_text(problem):
  return TASK['instruction'] + '\n\n' + problem


def completion_text(problem):
  return user_text(problem) + TASK['completion_suffix']


def score_sample(text, gold):
  """final = the text after the last thought-channel close (the whole text when the thought never closed or never opened)."""
  closed = THOUGHT_CLOSE in text
  final = text.rsplit(THOUGHT_CLOSE, 1)[1] if closed else text
  pred = aime_score.extract_last_boxed_integer(final)
  pred_any = pred if pred is not None else aime_score.extract_last_boxed_integer(text)
  return dict(think_opened=text.lstrip().startswith(THOUGHT_OPEN), think_closed=closed, prediction=pred, correct=pred == gold,
              prediction_anywhere=pred_any, correct_anywhere=pred_any == gold, final_chars=len(final))


def run_job(llm, job, seq):
  from vllm import SamplingParams
  s = TASK['sampling']
  v = TASK['variants'][job['variant']]
  params = SamplingParams(n=job.get('n') or s['n'], max_tokens=s['max_new_tokens'], temperature=s['temperature'], top_p=s['top_p'], top_k=s['top_k'],
                          min_p=s['min_p'], skip_special_tokens=False, stop=v.get('stop') or None, stop_token_ids=v['stop_token_ids'])
  t0 = time.time()
  if job['variant'] == 'chat':
    # rendered to text, then tokenized without special tokens: the pre-trained tokenizer's post-processor prepends <bos> (the IT
    # tokenizer's does not), so llm.chat gave [<bos>, <bos>, ...] (inspect-chat 2026-10-26 01:30); this matches the IT run's ids
    template = (Path(TASK['src']) / v['chat_template_file']).read_text()
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{'role': 'user', 'content': user_text(q['problem'])}], chat_template=template, tokenize=False,
                                     add_generation_prompt=True, **v['chat_template_kwargs']) for q in job['problems']]
    outs = llm.generate([{'prompt_token_ids': tok.encode(t, add_special_tokens=False)} for t in texts], sampling_params=params, use_tqdm=False)
  else:
    tok = llm.get_tokenizer()
    prompts = [{'prompt_token_ids': [TASK['bos_token_id']] + tok.encode(completion_text(q['problem']), add_special_tokens=False)} for q in job['problems']]
    outs = llm.generate(prompts, sampling_params=params, use_tqdm=False)
  dt = time.time() - t0
  lines, gen_tokens, correct = [], 0, 0
  for q, o in zip(job['problems'], outs):
    rec = dict(problem_idx=q['problem_idx'], answer=q['answer'], variant=job['variant'],
               prompt=([{'role': 'user', 'content': user_text(q['problem'])}] if job['variant'] == 'chat' else completion_text(q['problem'])),
               prompt_tokens=len(o.prompt_token_ids or []), prompt_head_ids=list(o.prompt_token_ids or [])[:4],
               rendered_prompt=o.prompt if o.prompt is not None else llm.get_tokenizer().decode(o.prompt_token_ids))
    samples = []
    for i, c in enumerate(o.outputs):
      gen_tokens += len(c.token_ids)
      sc = score_sample(c.text, q['answer'])
      correct += sc['correct']
      samples.append(dict(sample_idx=i, text=c.text, finish_reason=c.finish_reason, stop_reason=c.stop_reason, completion_tokens=len(c.token_ids), **sc))
    rec['samples'] = samples
    lines.append(json.dumps(rec, ensure_ascii=False))
  body = gzip.compress(('\n'.join(lines) + '\n').encode(), mtime=0)
  (OUT / f'{seq}.jsonl.gz.tmp').write_bytes(body)
  (OUT / f'{seq}.jsonl.gz.tmp').replace(OUT / f'{seq}.jsonl.gz')
  uri, lite = None, None
  if TASK.get('output_prefix'):  # user 2026-10-27 "yes use that" (Europe v6e-8): the job file stays in its region; only scores travel
    import subprocess
    uri = f'{TASK["output_prefix"]}/{job["job_id"]}.jsonl.gz'
    up = subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0', str(OUT / f'{seq}.jsonl.gz'), uri], capture_output=True, text=True, timeout=900)
    if up.returncode and 'precondition' not in up.stderr.lower():
      raise RuntimeError(f'regional upload of {job["job_id"]} failed: {up.stderr[-300:]}')
    keep = ('sample_idx', 'finish_reason', 'stop_reason', 'completion_tokens', 'think_opened', 'think_closed', 'prediction', 'correct',
            'prediction_anywhere', 'correct_anywhere', 'final_chars')
    lite = []
    for line in lines:
      r = json.loads(line)
      x = dict(problem_idx=r['problem_idx'], answer=r['answer'], variant=r['variant'],
               samples=[dict({k: sm.get(k) for k in keep}, text='') for sm in r['samples']])
      if job.get('keep_prompt'):  # inspection job: prompt + sample heads/tails for the pipeline checks
        x.update(rendered_prompt=r.get('rendered_prompt'), prompt_head_ids=r.get('prompt_head_ids'), prompt=r.get('prompt'))
        for sm, full in zip(x['samples'], r['samples']):
          sm['text'] = full['text'][:800] + full['text'][-1200:]
      lite.append(x)
  atomic(OUT / f'{seq}.json', dict(seq=seq, job_id=job['job_id'], lease=job['lease'], prompts=len(lines), sha256=hashlib.sha256(body).hexdigest(),
                                    ids=[q['problem_idx'] for q in job['problems']], seconds=dt, generated_tokens=gen_tokens,
                                    samples=sum(len(o.outputs) for o in outs), correct=correct, errors=0, finished_at=time.time(), uri=uri, lite=lite))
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
    progress(phase='GENERATING', job=job['job_id'], seq=p.stem, jobs_done=done, job_started=time.time(), engine_load_seconds=load_s)
    dt, toks = run_job(llm, job, p.stem)
    done += 1
    print(f'JOB_DONE {p.stem} {job["job_id"]} problems={len(job["problems"])} {dt:.0f}s {toks} tokens {toks / max(dt, 1e-9):.0f} tok/s', flush=True)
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
