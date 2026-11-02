"""Write manifest.json for gemma4-e4b-aime26-minerva4-20261026 and print its sha256."""
import hashlib
import json
from pathlib import Path
import urllib.request

HERE = Path(__file__).resolve().parent
MODELS = {'it': ('google/gemma-4-E4B-it', 'ee0ef6023621cff504d758262d4e04895a5af4a2'), 'pt': ('google/gemma-4-E4B', '411aa17b749aa952df1359d2dcea73917a544d9a')}
DATA_REPO, DATA_REV = 'MathArena/aime_2026', 'd61f486805306e6e6b5913504c07763a99e1b112'
MATHARENA_COMMIT = 'e921f1aa8bd09394a1506886a5d8b032ff591655'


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
  data = get(f'https://huggingface.co/datasets/{DATA_REPO}/resolve/{DATA_REV}/data/train-00000-of-00001.parquet')
  code = {p: sha((HERE / p).read_bytes()) for p in ('runner.py', 'tracked.py', 'host_setup.sh', 'aime_score.py', 'problems.jsonl', 'minerva4_examples.json', 'lmeval_minerva_utils.py')}
  m = dict(
      schema='gemma4-aime26-repro-manifest-v1', version=1, created='2026-10-26', jobman_experiment='gemma4-e4b-aime26-minerva4-20261026',
      decided=dict(task='user 2026-10-26: "do Minerva 4 MATH examples on pt and it" (after: Gemma 3 report Table 19 lists pre-trained MATH as 4-shot CoT; '
                        'lm-evaluation-harness minerva_math is the public 4-shot Minerva prompt)',
                   baselines=('zero-shot runs: it avg@16 0.485 (gemma4-e4b-it-aime26-repro-20261025, MathArena prompt + chat template + thinking); '
                              'pt 0.000 (IT chat template) / 0.002 (zero-shot completion) (gemma4-e4b-base-aime26-20261026)'),
                   held_fixed='problems, n=16, sampling (temperature 1.0 / top_p 0.95 / top_k 64), 32,768-token budget, engine, primary extraction; '
                              'identical prompt tokens for both models',
                   note='Minerva 4-shot is a reconstruction of the Gemma 3 report\'s "MATH 4-shot CoT" setting (Google publishes no exemplars); '
                        'harness decoding is greedy, this run keeps the AIME runs\' sampling; the it model gets no chat template or thinking here',
                   capacity='us-east5 v5p-32 held from the distillation; hosts split it/pt; host Gemma files removed at the end'),
      model=dict(revision='+'.join(f'{n}@{r}' for n, (_, r) in MODELS.items())),
      models=models,
      dataset=dict(repo=DATA_REPO, revision=DATA_REV, split='train', file='data/train-00000-of-00001.parquet', parquet_sha256=sha(data), problems=30,
                   local='problems.jsonl (problem_idx, answer, problem; sorted by problem_idx)'),
      protocol=dict(
          bos_token_id=2, tools='none', decode_text='skip_special_tokens=False', system_prompt=None, chat_template=None,
          fewshot=dict(file='minerva4_examples.json', source='EleutherAI/lm-evaluation-harness @ d6de816 lm_eval/tasks/minerva_math/utils.py (list_fewshot_samples, '
                       'doc_to_text) + lm_eval/config/task.py defaults target_delimiter " ", fewshot_delimiter "\\n\\n"; until ["Problem:"]',
                       harness_utils_sha256=sha((HERE / 'lmeval_minerva_utils.py').read_bytes())),
          prompt=('<bos> + join("\\n\\n", ["Problem:\\n" + ex.problem + "\\n\\nSolution: " + ex.solution for the 4 examples]) + "\\n\\n" + '
                  '"Problem:\\n" + aime_problem + "\\n\\nSolution:"; plain text, identical tokens for it and pt; no MathArena instruction'),
          variants=dict(minerva4=dict(stop=['Problem:'], stop_token_ids=[1, 106, 50])),
          extraction=('primary (changed 2026-10-26 03:20 after inspect-it, before any production result: the it model ends with the Minerva line '
                      'and never writes \\boxed{}; 0/32 boxed vs 20/32 by the line): lm-evaluation-harness minerva_math get_unnormalized_answer '
                      '(verbatim) parsed as an integer 0..999 with the aime_score rule; secondary: last balanced \\boxed{} (the earlier AIME runs\' '
                      'extraction) and a strict regex of the Minerva line'),
          metric='avg@16 per model (primary); maj@16, pass@16, avg@4/8, truncation, parse failures'),
      decoding=dict(n=16, max_new_tokens=32768, temperature=1.0, top_p=0.95, top_k=64, min_p=0.0, seed_rule='engine seed 1; no per-request seeds',
                    source='identical to the IT run (Gemma 4 model card best practices; the pre-trained generation_config.json has the same values)'),
      engine=dict(backend='vllm-torchtpu', max_model_len=34816, max_num_batched_tokens=16384, max_num_seqs=128, hbm_utilization=0.85, seed=1,
                  prefix_caching=True, precision='bfloat16 (model dtype)', shard_cache_gib=0,
                  # one TP1 engine per host (2 KV heads; the 16 GB model fits one chip); multi-host slices use the per-host split env
                  layouts={'v5p-32': dict(parts=4, chips_per_part=4, tp=1, split=True), 'v5p-64': dict(parts=8, chips_per_part=4, tp=1, split=True)}),
      engine_env={},
      backend_by_accelerator={'v5p-32': 'torchtpu', 'v5p-64': 'torchtpu'},
      runtime_torchtpu=dict(python='3.12.14 (uv)', vllm_torchtpu='0.29.0', vllm_torchtpu_core='0.29.0', torch='2.13.0', torch_tpu='0.2.0', jax='0.11.2',
                            libtpu='0.0.50', extra_packages=['huggingface_hub', 'numpy'],
                            host_prereqs=['loginctl enable-linger rebecca', 'mkdir -p /dev/shm/torch_tpu_cache/default']),
      runtime=dict(python='3.12.14 (uv)', vllm_tpu='0.31.0', tpu_inference='0.31.0', torch_backend='cpu', extra_packages=['huggingface_hub[hf_transfer]', 'numpy']),
      code=code,
      capacity=dict(region='us-east5', pool_run='AIMEM', pool_accelerators=['v5p-32'], non_pool_accelerators=[], us_east5_unowned_ok=[],
                    zones=['us-east5-a', 'us-east5-b', 'us-east5-c'], pause_at_launch={}),
      outputs=dict(run_dir='/home/rebecca/gemma4-e4b-aime26-minerva4-20261026', bucket_prefix='gs://rebecca_east5/evals/gemma4-e4b-aime26-minerva4-20261026', hf='never'),
      wandb=dict(entity='yec01764', project='gemma4-aime26-repro'),
  )
  body = json.dumps(m, indent=1, sort_keys=True).encode()
  (HERE / 'manifest.json').write_bytes(body)
  print(sha(body), {n: round(x['bytes'] / 2**30, 1) for n, x in models.items()})


if __name__ == '__main__':
  main()
