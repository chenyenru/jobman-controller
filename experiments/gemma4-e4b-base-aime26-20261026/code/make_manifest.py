"""Write manifest.json for gemma4-e4b-base-aime26-20261026 and print its sha256."""
import hashlib
import json
from pathlib import Path
import urllib.request

HERE = Path(__file__).resolve().parent
MODEL_REPO, MODEL_REV = 'google/gemma-4-E4B', '411aa17b749aa952df1359d2dcea73917a544d9a'
IT_REPO, IT_REV = 'google/gemma-4-E4B-it', 'ee0ef6023621cff504d758262d4e04895a5af4a2'
DATA_REPO, DATA_REV = 'MathArena/aime_2026', 'd61f486805306e6e6b5913504c07763a99e1b112'
MATHARENA_COMMIT = 'e921f1aa8bd09394a1506886a5d8b032ff591655'


def get(url):
  with urllib.request.urlopen(url, timeout=120) as r:
    return r.read()


def sha(b):
  return hashlib.sha256(b).hexdigest()


def model_files():
  tree = json.loads(get(f'https://huggingface.co/api/models/{MODEL_REPO}/tree/{MODEL_REV}?recursive=true'))
  files, total = {}, 0
  for x in tree:
    if x['type'] != 'file' or x['path'] == '.gitattributes':
      continue
    total += x['size']
    files[x['path']] = x['lfs']['oid'] if x.get('lfs') else sha(get(f'https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}/{x["path"]}'))
  return files, total


def main():
  files, total = model_files()
  data = get(f'https://huggingface.co/datasets/{DATA_REPO}/resolve/{DATA_REV}/data/train-00000-of-00001.parquet')
  template = get(f'https://huggingface.co/{IT_REPO}/resolve/{IT_REV}/chat_template.jinja')
  assert template == (HERE / 'it_chat_template.jinja').read_bytes()
  code = {p: sha((HERE / p).read_bytes()) for p in ('runner.py', 'tracked.py', 'host_setup.sh', 'aime_score.py', 'problems.jsonl', 'it_chat_template.jinja')}
  m = dict(
      schema='gemma4-aime26-repro-manifest-v1', version=1, created='2026-10-26', jobman_experiment='gemma4-e4b-base-aime26-20261026',
      decided=dict(task='user 2026-10-26: "now try to do the same aime 2026 no tools evaluation on gemma-4-e4b (non instruction tuned version)"',
                   prompt='"Run zero-shot + IT template" (both variants, reported side by side)',
                   baseline='gemma4-e4b-it-aime26-repro-20261025 manifest 4abd097f: IT avg@16 0.485 (233/480); model card IT 42.5%. The card publishes no '
                            'AIME number for the pre-trained model.',
                   held_fixed='problems, n=16, sampling, 32,768-token budget, engine, extraction and metric identical to the IT run; only the model and '
                              'the prompt variant differ',
                   capacity='us-east5 v5p-32 held from the distillation for this eval; host Gemma files removed at the end so the distillation fits'),
      model=dict(repo=MODEL_REPO, revision=MODEL_REV, local_name=f'gemma-4-E4B-it-{MODEL_REV[:12]}', bytes=total, files=files,
                 ),
      dataset=dict(repo=DATA_REPO, revision=DATA_REV, split='train', file='data/train-00000-of-00001.parquet', parquet_sha256=sha(data), problems=30,
                   local='problems.jsonl (problem_idx, answer, problem; sorted by problem_idx)'),
      protocol=dict(
          instruction='Put your final answer within \\boxed{}.\nThe answer is an integer between 0 and 999 inclusive.',
          instruction_source=(f'eth-sri/matharena @ {MATHARENA_COMMIT[:7]} configs/competitions/aime/aime_2026.yaml "instruction"; '
                              'src/matharena/runner.py appends "\\n\\n{problem}"'),
          bos_token_id=2, tools='none', decode_text='skip_special_tokens=False',
          variants=dict(
              chat=dict(chat_template_file='it_chat_template.jinja', chat_template_sha256=sha(template), chat_template_source=f'{IT_REPO} @ {IT_REV[:7]}',
                        chat_template_kwargs=dict(enable_thinking=True), stop=[], stop_token_ids=[1, 106, 50],
                        rule=('byte-identical to the IT run: the IT chat template (the pre-trained repo ships none) with enable_thinking=True -> '
                              '<bos><|turn>system\\n<|think|>\\n<turn|>\\n<|turn>user\\n{instruction}\\n\\n{problem}<turn|>\\n<|turn>model\\n; '
                              'stop tokens = the IT generation_config eos ids (<eos>, <turn|>, <|tool_response>); same token ids in both tokenizers '
                              '(checked)')),
              completion=dict(suffix='\nSolution:', stop=['\nProblem:'], stop_token_ids=[1],
                              rule='zero-shot plain text: <bos> + instruction + "\\n\\n" + problem + "\\nSolution:"; stops at <eos> or "\\nProblem:"')),
          extraction=('final answer = text after the last "<channel|>" (whole text when there is none); prediction = the last balanced '
                      '\\boxed{} of the final answer as an integer 0..999 (aime_score.py, unchanged from the IT run)'),
          metric='avg@16 per variant (primary); also maj@16, pass@16, avg@4/avg@8, truncation, parse failures'),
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
      capacity=dict(region='us-east5', pool_run='AIMEB', pool_accelerators=['v5p-32'], non_pool_accelerators=[], us_east5_unowned_ok=[],
                    zones=['us-east5-a', 'us-east5-b', 'us-east5-c'], pause_at_launch={}),
      outputs=dict(run_dir='/home/rebecca/gemma4-e4b-base-aime26-20261026', bucket_prefix='gs://rebecca_east5/evals/gemma4-e4b-base-aime26-20261026', hf='never'),
      wandb=dict(entity='yec01764', project='gemma4-aime26-repro'),
  )
  body = json.dumps(m, indent=1, sort_keys=True).encode()
  (HERE / 'manifest.json').write_bytes(body)
  print(sha(body), round(total / 2**30, 1), 'GiB', len(files), 'model files')


if __name__ == '__main__':
  main()
