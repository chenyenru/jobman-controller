"""Write manifest.json for gemma4-26b-a4b-base-math500-minerva4-20261027 and print its sha256."""
import hashlib
import json
from pathlib import Path
import urllib.request

HERE = Path(__file__).resolve().parent
MODELS = {'pt': ('google/gemma-4-26B-A4B', '24548b62aa021d562695c04aaf7758a1ea47990b')}
DATA_REPO, DATA_REV = 'HuggingFaceH4/MATH-500', '6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be'


def get(url):
  with urllib.request.urlopen(url, timeout=120) as r:
    return r.read()


def sha(b):
  return hashlib.sha256(b).hexdigest()


def model_files(repo, rev):
  tree = json.loads(get(f'https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true'))
  files, total = {}, 0
  for x in tree:
    if x['type'] != 'file' or x['path'] == '.gitattributes':
      continue
    total += x['size']
    files[x['path']] = x['lfs']['oid'] if x.get('lfs') else sha(get(f'https://huggingface.co/{repo}/resolve/{rev}/{x["path"]}'))
  return files, total


def main():
  models = {}
  for n, (repo, rev) in MODELS.items():
    files, total = model_files(repo, rev)
    models[n] = dict(repo=repo, revision=rev, local_name=f'{repo.split("/")[1]}-{rev[:12]}', bytes=total, files=files)
  data = get(f'https://huggingface.co/datasets/{DATA_REPO}/resolve/{DATA_REV}/test.jsonl')
  code = {p: sha((HERE / p).read_bytes()) for p in ('runner.py', 'tracked.py', 'host_setup.sh', 'problems.jsonl', 'minerva4_examples.json', 'lmeval_minerva_utils.py', 'score.py', 'supervisor.py')}
  m = dict(
      schema='gemma4-math500-minerva4-manifest-v1', version=1, created='2026-10-26', jobman_experiment='gemma4-26b-a4b-base-math500-minerva4-20261027',
      decided=dict(task='user 2026-10-27: "can you also try Gemma-4-26B-A4B pretrained on MATH"',
                   protocol='identical to gemma4-e4b-math500-minerva4-20261026 (MATH-500, lm-eval minerva_math 4-shot, greedy, 4,096 tokens, harness '
                            'exact_match + math_verify); only the model differs',
                   baselines='e4b: pt exact_match 0.214 / math_verify 0.226; it 0.816 / 0.840',
                   capacity='us-east5 pool first (next free slice), us-east5 only; one TP4 engine per host; cached Qwen model removed on a host only if its disk is short'),
      model=dict(models['pt']),  # single model (host_setup.sh downloads m['model'])
      models=models,
      dataset=dict(repo=DATA_REPO, revision=DATA_REV, file='test.jsonl', sha256=sha(data), problems=500,
                   local='problems.jsonl (problem_idx 1..500 in file order, unique_id, subject, level, problem, solution, answer_h4)',
                   gold='harness process_docs on the solution: normalize_final_answer(remove_boxed(last_boxed_only_string(solution))) (answer_h4 kept for reference)'),
      protocol=dict(
          bos_token_id=2, tools='none', decode_text='skip_special_tokens=False', system_prompt=None, chat_template=None,
          fewshot=dict(file='minerva4_examples.json', source='EleutherAI/lm-evaluation-harness @ d6de816 lm_eval/tasks/minerva_math/utils.py (list_fewshot_samples, '
                       'doc_to_text) + lm_eval/config/task.py defaults target_delimiter " ", fewshot_delimiter "\\n\\n"; until ["Problem:"]',
                       harness_utils_sha256=sha((HERE / 'lmeval_minerva_utils.py').read_bytes())),
          prompt=('<bos> + join("\\n\\n", ["Problem:\\n" + ex.problem + "\\n\\nSolution: " + ex.solution for the 4 examples]) + "\\n\\n" + '
                  '"Problem:\\n" + problem + "\\n\\nSolution:"; plain text, identical tokens for it and pt; harness doc_to_text'),
          variants=dict(minerva4=dict(stop=['Problem:'], stop_token_ids=[1, 106, 50])),
          scoring=('controller-side with the harness code verbatim (score.py -> lmeval_minerva_utils.process_results): exact_match (the "Final Answer" '
                   'line, normalize_final_answer, sympy is_equiv) and math_verify (verify(parse(solution), parse(completion))); scoring venv sympy 1.14.0, '
                   'antlr4-python3-runtime 4.11.0, math-verify 0.9.0'),
          metric='exact_match and math_verify accuracy per model over 500 problems (both reported, as the harness does); per subject and level; truncation'),
      decoding=dict(n=1, max_new_tokens=4096, temperature=0.0, source='greedy as lm-eval minerva_math (do_sample false, temperature 0); max_new_tokens 4,096 (user choice)'),
      engine=dict(backend='vllm-torchtpu', max_model_len=8192, max_num_batched_tokens=16384, max_num_seqs=128, hbm_utilization=0.85, seed=1,
                  prefix_caching=True, precision='bfloat16 (model dtype)', shard_cache_gib=0,
                  # one TP1 engine per host (2 KV heads; the 16 GB model fits one chip); multi-host slices use the per-host split env
                  layouts={'v5p-32': dict(parts=4, chips_per_part=4, tp=4, split=True), 'v5p-64': dict(parts=8, chips_per_part=4, tp=4, split=True),
                           'v6e-32': dict(parts=8, chips_per_part=4, tp=4, split=True), 'v6e-64': dict(parts=16, chips_per_part=4, tp=4, split=True)}),  # 26B MoE (~48 GB bf16): one TP4 engine per host
      engine_env={},
      backend_by_accelerator={'v5p-32': 'torchtpu', 'v5p-64': 'torchtpu', 'v6e-32': 'torchtpu', 'v6e-64': 'torchtpu'},
      runtime_torchtpu=dict(python='3.12.14 (uv)', vllm_torchtpu='0.29.0', vllm_torchtpu_core='0.29.0', torch='2.13.0', torch_tpu='0.2.0', jax='0.11.2',
                            libtpu='0.0.50', extra_packages=['huggingface_hub', 'numpy'],
                            host_prereqs=['loginctl enable-linger rebecca', 'mkdir -p /dev/shm/torch_tpu_cache/default']),
      runtime=dict(python='3.12.14 (uv)', vllm_tpu='0.31.0', tpu_inference='0.31.0', torch_backend='cpu', extra_packages=['huggingface_hub[hf_transfer]', 'numpy']),
      code=code,
      capacity=dict(region='us-east5', pool_run='MATH26B', pool_accelerators=['v5p-32', 'v5p-64', 'v6e-32', 'v6e-64'], non_pool_accelerators=[], us_east5_unowned_ok=[],
                    zones=['us-east5-a', 'us-east5-b', 'us-east5-c'], pause_at_launch={}),
      outputs=dict(run_dir='/home/rebecca/gemma4-26b-a4b-base-math500-minerva4-20261027', bucket_prefix='gs://rebecca_east5/evals/gemma4-26b-a4b-base-math500-minerva4-20261027', hf='never'),
      wandb=dict(entity='yec01764', project='gemma4-math500-minerva4'),
  )
  body = json.dumps(m, indent=1, sort_keys=True).encode()
  (HERE / 'manifest.json').write_bytes(body)
  print(sha(body), {n: round(x['bytes'] / 2**30, 1) for n, x in models.items()})


if __name__ == '__main__':
  main()
