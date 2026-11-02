"""Write manifest.json (versioned protocol of qwen38-27b-vero-chartqa-20261023) and print its sha256.

Model file sha256 values: LFS oids from the Hugging Face tree API for the weights; small non-LFS files are fetched and
hashed here (a few MB).
"""
import hashlib
import json
from pathlib import Path
import urllib.request

HERE = Path(__file__).resolve().parent
MODEL_REPO, MODEL_REV = 'Qwen/Qwen3.8-27B', '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
DS_REPO, DS_REV, DS_FILE = 'lmms-lab-encoder/ChartQA', '9e63b7df1592a1c2158e735cc1725454aef0d6d9', 'data/test-00000-of-00001.parquet'
DS_SHA = '165263505f2998aba65d819b44be832edecd92d676fee2c030645f784cd55d06'


def get(url):
  with urllib.request.urlopen(url, timeout=120) as r:
    return r.read()


def sha(b):
  return hashlib.sha256(b).hexdigest()


def model_files():
  tree = json.loads(get(f'https://huggingface.co/api/models/{MODEL_REPO}/tree/{MODEL_REV}?recursive=true'))
  files, total = {}, 0
  for x in tree:
    if x['type'] != 'file' or x['path'] in ('.gitattributes',):
      continue
    total += x['size']
    if x.get('lfs'):
      files[x['path']] = x['lfs']['oid']
    else:
      files[x['path']] = sha(get(f'https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}/{x["path"]}'))
  return files, total


def main():
  files, total = model_files()
  code = {p: sha((HERE / p).read_bytes()) for p in ('runner.py', 'tracked.py', 'host_setup.sh', 'score.py', 'answer_key.jsonl')}
  vero = {str(p.relative_to(HERE)): sha(p.read_bytes()) for p in sorted((HERE / 'vero').rglob('*')) if p.is_file()}
  m = dict(
      schema='qwen38-vero-chartqa-manifest-v1', version=1, created='2026-10-23', jobman_experiment='qwen38-27b-vero-chartqa-20261023',
      decided=dict(request='can you try running Qwen3.8-27B vllm on v6e-8 for chartqa', protocol_choice="Vero600k's ChartQA",
                   capacity_choice='Join the east5 pool too', priority='i want you to prioritize this as top 1'),
      model=dict(repo=MODEL_REPO, revision=MODEL_REV, local_name=f'Qwen3.8-27B-{MODEL_REV[:12]}', architecture='Qwen3_5ForConditionalGeneration',
                 dtype='bfloat16', bytes=total, files=files),
      dataset=dict(repo=DS_REPO, alias_of='lmms-lab/ChartQA', revision=DS_REV, file=DS_FILE, sha256=DS_SHA, split='test', rows=2500,
                   selection='all 2500 rows in parquet order (doc_id = row index)', answer_key='answer_key.jsonl'),
      protocol=dict(
          task='chartqa_reasoning (tpu-vero-eval fork of lmms-eval; the Vero-8I ChartQA task)', shots=0,
          pre_prompt='', post_prompt='', doc_to_text='question', system_prompt=None,
          message='one user turn: [image_url (PNG base64 of image.convert("RGB"), native resolution, no client resize), text]',
          chat_template="model's own chat_template.jinja at the pinned revision, default kwargs (enable_thinking default = on; "
                        "reasoning_effort default = xhigh, which the template injects as its reasoning instruction)",
          image_processing="vLLM's Qwen3VLProcessor smart resize per the model's preprocessor_config (shortest_edge 65536, longest_edge 16777216 px)",
          metric='relaxed_overall (mean), relaxed_human_split, relaxed_augmented_split via chartqa_process_results: extract_final_answer '
                 '(text after </think>, <answer> or last \\boxed preferred) + relaxed_correctness (5% numeric tolerance)',
          cross_family_note='Vero-8I/8T numbers come from Qwen3-VL-8B-based models; this is a different model family (label differences as such)'),
      decoding=dict(n=1, max_new_tokens=16384, temperature=0.6, top_p=0.95, top_k=-1, presence_penalty=0.0, engine_seed=1,
                    per_request_seed=None, stops='model EOS only (generation_config eos [248046, 248044])',
                    budget_note='max_model_len 16384 as in the Vero launcher, so generation is capped at 16384 - prompt tokens'),
      engine=dict(backend='vLLM on TPU (tpu-inference), in-process', max_model_len=16384, max_num_batched_tokens=16384, max_num_seqs=16,
                  hbm_utilization=0.85, seed=1, prefix_caching=False, precision='bfloat16 weights/activations (model dtype)',
                  layouts={'v6e-8': dict(parts=1, chips_per_part=8, tp=8, split=False),
                           'v6e-32': dict(parts=8, chips_per_part=4, tp=4, split=True),
                           'v6e-64': dict(parts=16, chips_per_part=4, tp=4, split=True),
                           'v5p-32': dict(parts=4, chips_per_part=4, tp=4, split=True),
                           'v5p-64': dict(parts=8, chips_per_part=4, tp=4, split=True)},
                  data_parallel='each host runs an independent engine on its own chips (the Vero SHARDED=1 mode); jobs of docs are '
                                'dispatched per host; outputs do not depend on which host ran a doc beyond sampling randomness'),
      runtime=dict(python='3.12.14 (uv)', vllm_tpu='0.31.0', tpu_inference='0.31.0', torch_backend='cpu'),
      code=code, vero_files=vero, vero_source='/home/rebecca/controller/qwen3vl-chartqa-v6e32-20260914/source-a6-work/vendor/tpu-vero-eval (no git; files copied byte-for-byte)',
      capacity=dict(region='us-east5', pool_run='CHARTQA', pool_accelerators=['v5p-64', 'v6e-64', 'v6e-32', 'v5p-32'], non_pool_accelerators=['v6e-8'],
                    zones=['us-east5-a', 'us-east5-b', 'us-east5-c']),
      outputs=dict(run_dir='/home/rebecca/qwen38-27b-vero-chartqa-20261023', bucket_prefix='gs://rebecca_east5/evals/qwen38-27b-vero-chartqa-20261023',
                   hf='never'),
      wandb=dict(entity='yec01764', project='qwen38-vero-chartqa'),
  )
  body = json.dumps(m, indent=1, sort_keys=True).encode()
  (HERE / 'manifest.json').write_bytes(body)
  print(sha(body), total / 2**30, 'GiB', len(files), 'model files')


if __name__ == '__main__':
  main()
