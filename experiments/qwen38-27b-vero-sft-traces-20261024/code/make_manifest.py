"""Write manifest.json for qwen38-27b-vero-sft-traces-20261024 and print its sha256."""
import hashlib
import json
from pathlib import Path
import urllib.request

HERE = Path(__file__).resolve().parent
MODEL_REPO, MODEL_REV = 'Qwen/Qwen3.8-27B', '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
VERO_COMMIT = '025ca3c800fc95224c86323c1f7fd33dceed3090'
RLVR = '/home/rebecca/grpo-gsm8k-20260912'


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
  sel = json.loads((HERE / 'selection-summary.json').read_text())
  code = {p: sha((HERE / p).read_bytes()) for p in ('runner.py', 'tracked.py', 'host_setup.sh', 'trace_score.py', 'partial_score.py', 'web_action_lenient.py',
                                                    'build_selection.py', 'selection.jsonl', 'topup.json', 'unsolved.py', 'build_extend.py', 'extend.json',
                                                    'scan_spatial.py', 'build_resample.py', 'resample.json', 'judge.py', 'classify_traces.py',
                                                    'survivors.py', 'build_resample2.py', 'resample2.json')}
  topup = json.loads((HERE / 'topup.json').read_text())
  extend = json.loads((HERE / 'extend.json').read_text())
  resample = json.loads((HERE / 'resample.json').read_text())
  resample2 = json.loads((HERE / 'resample2.json').read_text())
  vero = {str(p.relative_to(HERE)): sha(p.read_bytes()) for p in sorted((HERE / 'vero_reward').glob('*.py'))}
  import judge  # pylint: disable=import-outside-toplevel
  m = dict(
      schema='qwen38-vero-sft-traces-manifest-v1', version=9, supersedes='v8 f3eefeec (judge audit tags, 2026-10-30); v7 84562f4e (resample unsolved spatial + topup32k, 2026-10-29); v6 5b595ae3 (extend: every remaining row, completed 2026-10-29); v5 5b8797d8 (topups); v4 b7cacf00 (main 40k x 3, completed); v3 8c325081; v2 4fcd4bff; v1 8c2edbee', created='2026-10-24', jobman_experiment='qwen38-27b-vero-sft-traces-20261024',
      decided=dict(size='"10k per category. 3 samples each. need to do SFT on all" -> "actually no, we want 60k per domain" = 60k traces per domain',
                   categories='Chart and OCR + Spatial reasoning and action (Vero-600k)', prompt='"use qwen3.8-27b\'s official one" -> "No system + boxed suffix"',
                   effort='xhigh (template default)', concurrency='v5p "128, fall back 64/32"', priority='Top (before SAMP)', europe='Yes, same as ChartQA',
                   capacity='"use all of my v6e-32 available right now"; "Stop A and B now" -> "At trace-run launch"'),
      model=dict(repo=MODEL_REPO, revision=MODEL_REV, local_name=f'Qwen3.8-27B-{MODEL_REV[:12]}', bytes=total, files=files),
      dataset=dict(repo='zlab-princeton/Vero-600k', revision=sel['revision'], split='train', categories=['chart_ocr', 'spatial_action']),
      selection=dict(file='selection.jsonl', sha256=sel['sha256'], prompts=sel['selected'], per_category=dict(sel['by_category']),
                     rule='per category 20,000 rows; each source its proportional share (largest remainder), uniform random, seed "{config}:0"',
                     by_config=dict(sel['by_config']), by_reward_type=sel['by_reward_type']),
      protocol=dict(
          system_prompt=None,
          suffix='Please reason step by step, and put your final answer within \\boxed{}.', suffix_separator='\n',
          suffix_source=f'Qwen3.8-27B model card README.md @ {MODEL_REV[:7]} line 214 (MathVision fixed prompt); the card publishes no system prompt',
          user_turn='[image (bucketed, see image_preprocessing), text = row question with its "<image>" marker removed, stripped, + "\\n" + suffix]',
          image_side_grid=[128, 256, 384, 512, 640, 768, 1024, 1280, 1536, 2048, 2560, 3072, 4096],
          image_preprocessing=('v3 (user 2026-10-25 "Bucket sizes + cache all"): PIL open -> RGB -> each side independently resized to the nearest '
                               'image_side_grid value (ties to the smaller) with LANCZOS -> PNG. Reason: on vLLM-TPU 0.31 the Qwen3-VL vision encoder '
                               'runs op by op through torchax and is compiled per image size (~100 s per new size; py-spy 2026-10-25). The stored '
                               'SFT/RL prompt uses this same image; records keep original_sha256/original_size and the bucketed image_sha256/size.'),
          stored_prompt='the user turn only (no system message); the SFT target is "<think>\\n" + teacher completion',
          teacher_template_system=('Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider '
                                   'plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.'),
          teacher_template_note="Qwen3.8 chat template defaults (enable_thinking on, reasoning_effort xhigh): the template's own system line above is "
                                'teacher-side only and is not part of the stored prompt',
          verification=f'trace_score.py: format_ok = one </think> + reasoning + final answer with a non-empty \\boxed{{}}; accuracy = Vero acc_reward '
                       f'(vero_reward @ zlab-princeton/vero {VERO_COMMIT[:7]}, unchanged) on the final answer; the RL reward should use the same checks'),
      decoding=dict(n=3, max_new_tokens=16384, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0,
                    seed_salt='qwen38-vero-sft-v1', seed_rule='none per request (tpu-inference rejects per-request seeds: v1 failed its inspection job '
                    'with "JAX does not support per-request seed"); engine seed 1; samples are not individually reproducible',
                    source='Qwen3.8-27B model card Best Practices, thinking mode'),
      # v5: max_model_len 36864 for the 32k-token pilot answers + prompt
      engine=dict(backend='vLLM on TPU (tpu-inference), in-process', max_model_len=36864, max_num_batched_tokens=16384, max_num_seqs=32,
                  max_num_seqs_by_accelerator={'v5p': [128, 64, 32], 'v6e': [32, 16]}, hbm_utilization=0.85, seed=1, prefix_caching=True,
                  shard_cache_gib=8, precision='bfloat16 (model dtype)',
                  layouts={'v6e-8': dict(parts=1, chips_per_part=8, tp=8, split=False), 'v6e-32': dict(parts=8, chips_per_part=4, tp=4, split=True),
                           'v6e-64': dict(parts=16, chips_per_part=4, tp=4, split=True), 'v5p-32': dict(parts=4, chips_per_part=4, tp=4, split=True),
                           'v5p-64': dict(parts=8, chips_per_part=4, tp=4, split=True),
                           'v5p-16': dict(parts=2, chips_per_part=4, tp=4, split=True)}),  # v5: user "is v5p-16 used" -> same per-host TP4 as v5p-64
      engine_env=dict(JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS='0', JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES='-1', NUM_PRECOMPILE_WORKERS='16'),
      # v4 (user 2026-10-25 "Switch, validate multi-host"): vllm-torchtpu (native PyTorch on TPU) benchmarked ~14x the tokens/s of
      # tpu-inference on v6e-8 (785 vs ~56 tok/s; 7 vs 25-35 min cold load); slice types use it once validated, else tpu-inference.
      # validated 2026-10-25: v6e-8 TP8 785 tok/s (84 seqs, 7.1 min load); v5p-64 per-host TP4 with the split env 714 tok/s (84 seqs, 10.7 min)
      backend_by_accelerator={'v6e-8': 'torchtpu', 'v6e-16': 'torchtpu', 'v6e-32': 'torchtpu', 'v6e-64': 'torchtpu', 'v5p-16': 'torchtpu', 'v5p-32': 'torchtpu',
                              'v5p-64': 'torchtpu'},
      runtime_torchtpu=dict(python='3.12.14 (uv)', vllm_torchtpu='0.29.0', vllm_torchtpu_core='0.29.0', torch='2.13.0', torch_tpu='0.2.0', jax='0.11.2',
                            libtpu='0.0.50', extra_packages=['pillow', 'pyarrow', 'huggingface_hub', 'math-verify', 'sympy', 'langdetect', 'nltk', 'numpy'],
                            host_prereqs=['loginctl enable-linger rebecca (logind RemoveIPC deleted /dev/shm segments of the multiprocess TP workers)',
                                          'mkdir -p /dev/shm/torch_tpu_cache/default (torch-tpu tier-2 compile cache lock files)']),
      runtime=dict(python='3.12.14 (uv)', vllm_tpu='0.31.0', tpu_inference='0.31.0', torch_backend='cpu',
                   extra_packages=['pillow', 'pyarrow', 'huggingface_hub[hf_transfer]', 'math-verify', 'sympy', 'langdetect', 'nltk', 'numpy']),
      code=code, vero_reward=dict(commit=VERO_COMMIT, files=vero, source='zlab-princeton/vero vero-rl/vero_reward (byte-for-byte)'),
      capacity=dict(region='us-east5', pool_run='VEROSFT', pool_accelerators=['v5p-64', 'v6e-64', 'v6e-32', 'v5p-32'], non_pool_accelerators=['v6e-8', 'v5p-16'],
                    us_east5_unowned_ok=['v5p-16'],
                    zones=['us-east5-a', 'us-east5-b', 'us-east5-c'], europe='europe-west4 slots no other experiment owns (v6e-8, v6e-16, v6e-32)',
                    pause_at_launch={'gemma4-26b-a4b-pt98k-sft309-rlvr-beta0-20261020': f'{RLVR}/pt98k-sft309-rlvr-beta0-20261020',
                                     'gemma4-26b-a4b-pt98k-sft103-rlvr-beta0-20261020': f'{RLVR}/pt98k-sft103-rlvr-beta0-20261020',
                                     'gemma4-26b-a4b-pt98k-base-rlvr-beta0-20261022': f'{RLVR}/pt98k-base-rlvr-beta0-20261022',
                                     'gemma4-rlzero-behavior-sampling-20261023': '/home/rebecca/gemma4-rlzero-behavior-sampling-20261023'}),
      outputs=dict(regional='slices outside us-east5 upload job files to their own region bucket (e.g. gs://rebecca_europe_west4/sft/...); only summaries reach the controller',
                   run_dir='/home/rebecca/qwen38-27b-vero-sft-traces-20261024',
                   bucket_prefix='gs://rebecca_east5/sft/qwen38-27b-vero-sft-traces-20261024', hf='never'),
      wandb=dict(entity='yec01764', project='qwen38-vero-sft-traces'),
      topup=dict(file='topup.json', sha256=sha((HERE / 'topup.json').read_bytes()), rule=topup['rule'], jobs=len(topup['jobs']),
                 prompts=sum(len(j['ids']) for j in topup['jobs']),
                 decided='user 2026-10-25: "i want those sources well represented" -> "Yes, all three" (aitw/mind2web rescore + canonical action format in SFT '
                         'targets + top-up) and "Pilot 32k budget first" (jigsaw 2D); capacity "Pause A/B/C/SAMP again"'),
      extend=dict(file='extend.json', sha256=sha((HERE / 'extend.json').read_bytes()), rule=extend['rule'], jobs=len(extend['jobs']),
                  prompts=sum(len(j['ids']) for j in extend['jobs']),
                  decided=('user 2026-10-26: "actually it should be we choose a larger subset first, run distillation, and filter so that the resulting is '
                           '60k" -> "60k distinct prompts" per domain, "20% margin" (same seed, more samples), "Proportional after filter"; then '
                           '"Yes, all rows" and weak sources "Same as now". Filter (SFT export, not this run): 60k distinct prompts per domain with '
                           '>=1 correct well-formatted trace, each source near its proportional share, shortfalls filled from high-yield sources in '
                           'the same domain')),
      resample=dict(file='resample.json', sha256=sha((HERE / 'resample.json').read_bytes()), rule=resample['rule'], jobs=len(resample['jobs']),
                    prompts=sum(len(j['ids']) for j in resample['jobs']),
                    decided=('user 2026-10-29 "do 1 and 2" after the v6 extend finished with ~55.2k solved spatial prompts (target 60k; Vero-600k has '
                             'no spatial rows left): (1) un-hold the jigsaw_2d 32k top-up (topup32k, held 2026-10-26 "pause the top up runs for '
                             'now"); (2) extra samples on still-unsolved spatial prompts, recipe of the 2026-10-25 top-up (8 samples; jigsaw_2d '
                             'at 32k)')),
      resample2=dict(file='resample2.json', sha256=sha((HERE / 'resample2.json').read_bytes()), rule=resample2['rule'], jobs=len(resample2['jobs']),
                     prompts=sum(len(j['ids']) for j in resample2['jobs']),
                     decided=('user 2026-11-01 "For spatial and action category, try to sample more fromGameQA and visual jigsaw 2d." after all 4,383 '
                              'generation jobs left spatial at 53,308 prompts under the recommended filter (target 60k; no spatial rows left)')),
      judge=dict(
          decided=('user 2026-10-30 "also have the following: 1. Tag 1 CoT different from ground truth 2. Logically inconsistent 3. Reasoning is '
                   'weird" -> judge "Qwen3.8-27B", "With image", "Now, lower priority", "Tag only, decide later" (no trace is dropped by these tags)'),
          rule=('one judge job per collected generation job (job_id judge-<source>), created as sources are collected; dispatched only to a slice in '
                'the source file\'s region (source read from that region\'s bucket, sha256 checked; only the summary crosses) and only to hosts '
                'running this bundle; a host takes one judge job after every 3 generation jobs, or whenever no generation job is left; the first '
                'judge job (a us-east5 source) is inspected by hand before any other is sent'),
          traces=('every correct trace (Vero strict, or tolerant web_action) gets the deterministic tag-1 check; the first '
                  f'{judge.JUDGE_PER_PROMPT} correct traces of each prompt in the job that stopped naturally with format_ok are judged'),
          deterministic_tag1=('last \\boxed{} inside <think>, else the last "answer is X" there, graded with the final-answer matcher (Vero acc_reward; '
                              'tolerant parser too for web_action): match / mismatch / none'),
          model='the teacher (manifest model), same engine and image preprocessing as generation', thinking='on', reasoning_effort=judge.JUDGE_EFFORT,
          decoding=dict(n=1, max_new_tokens=judge.JUDGE_MAX_TOKENS, temperature='manifest decoding', top_p='manifest decoding', top_k='manifest decoding',
                        min_p='manifest decoding'),
          user_turn='[source image (bucketed as in generation), judge prompt with @@QUESTION@@ (row question without the boxed suffix), '
                    '@@REFERENCE@@ (ground truth), @@REASONING@@ (trace before </think>), @@FINAL@@ (after)]',
          prompt=judge.PROMPT, prompt_sha256=sha(judge.PROMPT.encode()),
          revision=('r2 2026-10-30 after the first inspection job (manifest 0a9caf6b, 7 prompts / 10 traces, never released): "hallucination" '
                    'excludes estimated positions/coordinates, "dataset_speculation" requires the answer to rely on it, quote check ignores quote '
                    'characters; that job is rerun under this manifest'),
          elision=(f'reasoning over max_model_len - source prompt_tokens - {judge.JUDGE_OVERHEAD_TOKENS} - {judge.JUDGE_MAX_TOKENS} - 256 tokens keeps '
                   'its head and tail halves with an "[... N tokens omitted for length ...]" marker (recorded per judged trace)'),
          verification='tag 2 / tag 3 claims count as verified only if their quotes occur in the trace (whitespace/case-normalized substring); '
                       'claimed and verified counts are both kept',
          weird_codes=list(judge.WEIRD),
          outputs='<region bucket>/sft/<exp>/<manifest12>/jobs/judge-<source job>.jsonl.gz (one line per prompt: det + judged with the full judge '
                  'output and parsed verdict); summary counts under agg judge:<key>'),
  )
  body = json.dumps(m, indent=1, sort_keys=True).encode()
  (HERE / 'manifest.json').write_bytes(body)
  print(sha(body), round(total / 2**30, 1), 'GiB', len(files), 'model files')


if __name__ == '__main__':
  main()
