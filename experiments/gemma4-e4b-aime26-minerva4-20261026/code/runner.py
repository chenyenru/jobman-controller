"""Host runner: one vLLM-on-TPU engine per host for Gemma-4-E4B (it or pt, per host); AIME 2026 (no tools) with the Minerva 4-shot prompt.

User 2026-10-26: "do Minerva 4 MATH examples on pt and it". Both models get the identical plain-text prompt (no chat template):
<bos> + the lm-evaluation-harness minerva_math 4-shot context (examples verbatim, minerva4_examples.json) + "\n\n" +
"Problem:\n" + problem + "\n\nSolution:". Stops at "Problem:" (the harness's until) or <eos>/<turn|>/<|tool_response>.
Sampling, n, budget as the earlier AIME runs. Score: last balanced \\boxed{} integer (aime_score.py, primary); also the
Minerva "Final Answer: The final answer is $X$." line (secondary).

Jobs: <root>/jobs/<seq>.json {job_id, lease, model, variant, problems, n}; each host serves one model (task.json model_dir).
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


EX = json.loads((Path(TASK['src']) / 'minerva4_examples.json').read_text())


def minerva_text(problem):
  shots = EX['fewshot_delimiter'].join(f'Problem:\n{e["problem"]}\n\nSolution:{EX["target_delimiter"]}{e["solution"]}' for e in EX['examples'])
  return shots + EX['fewshot_delimiter'] + f'Problem:\n{problem}\n\nSolution:'


FINAL_RE = __import__('re').compile(r'Final Answer: The final answer is (.*?)\. I hope it is correct\.')


def minerva_final(text):
  m = FINAL_RE.findall(text)
  return aime_score.normalize_boxed_integer(m[-1]) if m else None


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
  tok = llm.get_tokenizer()
  prompts = [{'prompt_token_ids': [TASK['bos_token_id']] + tok.encode(minerva_text(q['problem']), add_special_tokens=False)} for q in job['problems']]
  outs = llm.generate(prompts, sampling_params=params, use_tqdm=False)
  dt = time.time() - t0
  lines, gen_tokens, correct = [], 0, 0
  for q, o in zip(job['problems'], outs):
    rec = dict(problem_idx=q['problem_idx'], answer=q['answer'], variant=job['variant'], model=job['model'], model_dir=TASK['model_dir'],
               prompt=minerva_text(q['problem']),
               prompt_tokens=len(o.prompt_token_ids or []), prompt_head_ids=list(o.prompt_token_ids or [])[:4],
               rendered_prompt=o.prompt if o.prompt is not None else llm.get_tokenizer().decode(o.prompt_token_ids))
    samples = []
    for i, c in enumerate(o.outputs):
      gen_tokens += len(c.token_ids)
      sc = score_sample(c.text, q['answer'])
      sc['minerva_prediction'] = minerva_final(c.text)
      sc['minerva_correct'] = sc['minerva_prediction'] == q['answer']
      correct += sc['correct']
      samples.append(dict(sample_idx=i, text=c.text, finish_reason=c.finish_reason, stop_reason=c.stop_reason, completion_tokens=len(c.token_ids), **sc))
    rec['samples'] = samples
    lines.append(json.dumps(rec, ensure_ascii=False))
  body = gzip.compress(('\n'.join(lines) + '\n').encode(), mtime=0)
  (OUT / f'{seq}.jsonl.gz.tmp').write_bytes(body)
  (OUT / f'{seq}.jsonl.gz.tmp').replace(OUT / f'{seq}.jsonl.gz')
  atomic(OUT / f'{seq}.json', dict(seq=seq, job_id=job['job_id'], lease=job['lease'], prompts=len(lines), sha256=hashlib.sha256(body).hexdigest(),
                                    ids=[q['problem_idx'] for q in job['problems']], seconds=dt, generated_tokens=gen_tokens,
                                    samples=sum(len(o.outputs) for o in outs), correct=correct, errors=0, finished_at=time.time()))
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
