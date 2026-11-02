"""Build the 2026-10-13 merge in analysis/merge-20261013/staged/ (mirrors the experiment dir); live files untouched.

Merge = production (branch geo3k-v3-opt-20261012 @ b60c3cc == source/) + dev-opt4 d3e4c91:
  continuous batching of training rollouts (QWEN3VL_DECODE_CB_*), rollout prompt width 384 with held-out eval kept at
  1024 (QWEN3VL_EVAL_PROMPT_LEN=1024, user 2026-10-13), training buckets [1024,1536,3072,4096,4480], max_sequence_length
  4480. Writes staged/, merge.diff (staged vs live) and prints every changed file's sha256.
usage: /home/rebecca/.venvs/jobman-v4/bin/python stage.py [evidence.json]
  evidence.json (optional): {"open_items": [...], "evidence_results": {...}} merged into the decision record.
"""
import hashlib, json, shutil, subprocess, sys
from pathlib import Path

R = Path('/home/rebecca/geo3k-8b-v3-v5p64-20261011')
D = R / 'analysis/merge-20261013'
S = D / 'staged'
DEV = R / 'dev-opt4/source'
DEV_COMMIT = subprocess.run(['git', '-C', str(DEV), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                            check=True).stdout.strip()
CODE = ['qwen3vl/sampler.py', 'qwen3vl/model.py', 'qwen3vl/grpo/runtime.py', 'qwen3vl/grpo/runner.py',
        'qwen3vl/rollout/qwen3vl_vanilla_rollout.py']
NEW_TESTS = ['tests/continuous_decode_test.py', 'tests/continuous_runtime_test.py', 'tests/prompt_width_test.py']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def replace_once(text, old, new, what):
  assert text.count(old) == 1, f'{what}: expected one match for {old!r}'
  return text.replace(old, new)


# 1. Start from the live experiment files the merge touches.
if S.exists():
  shutil.rmtree(S)
S.mkdir(parents=True)
shutil.copytree(R / 'source', S / 'source', ignore=shutil.ignore_patterns('__pycache__', '*.egg-info', '.ruff_cache', '.git'))
for f in ['config-train.yaml', 'launch_worker_train.sh', 'protocol-train.json', 'protocol-train.sha256',
          'test_preflight.py']:
  shutil.copy2(R / f, S / f)

# 2. Code: the dev-opt4 versions (dev-opt4 differs from source/ in exactly these files; checked below).
diff = subprocess.run(['diff', '-rq', '--exclude=__pycache__', '--exclude=*.egg-info', '--exclude=.git',
                       '--exclude=.ruff_cache', str(R / 'source'), str(DEV)], capture_output=True, text=True).stdout
expected = {f'Files {R}/source/{f} and {DEV}/{f} differ' for f in CODE} | {
    f'Only in {DEV}/tests: {Path(t).name}' for t in NEW_TESTS}
assert set(diff.strip().splitlines()) == expected, diff
for f in CODE + NEW_TESTS:
  shutil.copy2(DEV / f, S / 'source' / f)

# 3. Config: training rollouts at prompt width 384; buckets/max length to match; cache stays 5120 for the eval.
c = (S / 'config-train.yaml').read_text()
c = replace_once(c, '  prompt_length: 1024\n', '  prompt_length: 384\n', 'config')
c = replace_once(c, '  max_sequence_length: 5120\n', '  max_sequence_length: 4480\n', 'config')
c = replace_once(c, '  sequence_buckets:\n  - 2048\n  - 3072\n  - 4096\n  - 5120\n',
                 '  sequence_buckets:\n  - 1024\n  - 1536\n  - 3072\n  - 4096\n  - 4480\n', 'config')
assert '  cache_size: 5120\n' in c
(S / 'config-train.yaml').write_text(c)

# 4. Launcher: continuous batching + explicit held-out eval prompt width.
l = (S / 'launch_worker_train.sh').read_text()
anchor = 'export QWEN3VL_DEBUG_NONFINITE=0\n'
block = anchor + """# Continuous batching of training rollouts (2026-10-13, dev-opt4 %s; analysis/cb-check, integ-cb, integ-p384,
# reviews/review5-*, review6-*): a pool of 128 slots over a ring KV cache (prompt width + max_new = 4480 slots),
# 16-row admissions, 32-step decode segments, pool shrinks to 32 once every row is admitted. Same per-row seeds as
# grouped decode (QWEN3VL_DECODE_GROUP=2 still applies to any non-continuous caller). Held-out eval is unchanged.
export QWEN3VL_DECODE_CB_SLOTS=128 QWEN3VL_DECODE_CB_ADMIT=16 QWEN3VL_DECODE_CB_SEGMENT=32 QWEN3VL_DECODE_CB_MIN_SLOTS=32
# Training rollouts use rollout.prompt_length=384 (longest real prompt: 350 train / 345 test tokens); the held-out
# eval keeps its 1024-token prompt width (user, 2026-10-13), so its shapes match every earlier v3 eval design.
export QWEN3VL_EVAL_PROMPT_LEN=1024
""" % DEV_COMMIT
l = replace_once(l, anchor, block, 'launcher')
(S / 'launch_worker_train.sh').write_text(l)

# 5. Preflight: pin the new settings.
t = (S / 'test_preflight.py').read_text()
t = replace_once(t, "    assert c['training']['sequence_buckets']==[2048,3072,4096,5120]\n",
                 "    assert c['training']['sequence_buckets']==[1024,1536,3072,4096,4480] and c['training']['max_sequence_length']==4480\n"
                 "    assert c['rollout']['prompt_length']==384 and c['rollout']['cache_size']==5120\n"
                 "    L=(R/'launch_worker_train.sh').read_text()\n"
                 "    assert 'export QWEN3VL_DECODE_CB_SLOTS=128 QWEN3VL_DECODE_CB_ADMIT=16 QWEN3VL_DECODE_CB_SEGMENT=32 QWEN3VL_DECODE_CB_MIN_SLOTS=32' in L\n"
                 "    assert 'export QWEN3VL_EVAL_PROMPT_LEN=1024' in L and 1024+c['rollout']['max_new_tokens']<=c['rollout']['cache_size']\n",
                 'preflight')
(S / 'test_preflight.py').write_text(t)

# 6. Manifest.
P = json.loads((S / 'protocol-train.json').read_text())
parent = (R / 'protocol-train.sha256').read_text().strip()
P['parent_manifest_sha256'] = parent
for f in CODE + NEW_TESTS:
  P['file_sha256']['source/' + f] = sha(S / 'source' / f)
for f in ['config-train.yaml', 'launch_worker_train.sh', 'test_preflight.py']:
  P['file_sha256'][f] = sha(S / f)
P['config_sha256'] = sha(S / 'config-train.yaml')
P['decoding']['max_prompt_tokens'] = {'training_rollout': 384, 'held_out_eval': 1024}
P['decoding']['sampling_seeds'] = (
    'per-row keys (rollout.row_seeds from each chunk seed; user-approved 2026-10-12): training rollouts decode all 6 '
    'chunks per host in one continuously batched pool (decoding.continuous_batching), each row keyed by its own step, '
    'so a row\'s random stream equals grouped decode (QWEN3VL_DECODE_GROUP=2) with the same seeds; grouped decode '
    'remains for any non-continuous caller with an even chunk count. Held-out eval (19 chunks) keeps per-chunk greedy '
    'decode.')
P['decoding']['continuous_batching'] = (
    'training rollouts: QWEN3VL_DECODE_CB_SLOTS=128 ADMIT=16 SEGMENT=32 MIN_SLOTS=32 (sampler.'
    'generate_continuous_with_tokens): finished rows leave the pool, 16-row prefills refill it, ring KV cache of '
    'prompt width + max_new (4480) slots with one shared write cursor; each row keys its sampler by its own step, '
    'so its random stream equals grouped/batch decode with the same row seeds. Distribution evidence: '
    'analysis/cb-check (3,072 answers, same seeds: 19.4% token-identical vs 20.5% for a slot-permutation control, '
    'shared-prefix |dlogp| 0.006, accuracy 55.86% vs 56.15% +- 0.57%), analysis/c4cb + c4p384 (per-token spread). '
    'Held-out eval keeps per-chunk greedy decode at prompt width 1024 (QWEN3VL_EVAL_PROMPT_LEN=1024).')
topo = next(v for v in P.values() if isinstance(v, dict) and 'sequence_buckets' in v and 'max_sequence_length' in v)
topo['sequence_buckets'] = [1024, 1536, 3072, 4096, 4480]
topo['max_sequence_length'] = 4480
sp = P['source_patches']
# The branch commit is recorded outside the manifest (NOTES.md, branch history): writing it here would change the
# manifest hash after the commit and force another restage.
sp['branch'] = (f'chenyenru/qwen3vl-tpu geo3k-v3-opt-20261012, commit after b60c3cc recorded in '
                f'analysis/merge-20261013/NOTES.md (its qwen3vl/ and tests/ == source/ == dev-opt4 {DEV_COMMIT})')
sp['changes'] += [
    'continuous batching of training rollouts: sampler ring KV cache (_ring_*, _decode_continuous, '
    'generate_continuous_with_tokens), model kwarg decode_validity_mask_only, per-row step keys in _sample_token, '
    'rollout adapter generate_continuous, runtime generate_in_chunks(continuous=...) + QWEN3VL_DECODE_CB_*, runner '
    'passes continuous=True for training rollouts only; CPU tests tests/continuous_decode_test.py, '
    'tests/continuous_runtime_test.py',
    'sampler/_prefill cache_size override (CB ring = prompt width + max_new)',
    'runner: QWEN3VL_EVAL_PROMPT_LEN keeps the held-out eval prompt width; tests/prompt_width_test.py (left padding '
    'inert)',
]
sp['note_2026_10_13'] = ('Code = dev-opt4 %s (analysis/merge-20261013/stage.py copies exactly these files). '
                         'TPU-tested: integ-cb (00a9136 files), cb-check (cf3c2fc), integ-p384, c4cb, c4p384 and correctness3 '
                         '(3286a8b files == staged code); 3286a8b..%s adds only tests/prompt_width_test.py.' % (DEV_COMMIT, DEV_COMMIT))
P['performance']['note_2026_10_13'] = (
    'Warm rollout step (real-trainer harness, step 2, same prompts/seeds, no eval/checkpoint): 547.8 s (2026-10-12 '
    'merge, analysis/integ-timing attempt7) -> 474.1 s with continuous batching (integ-cb; generation on the slowest '
    'host 313.4 -> 244.2 s) -> 423.5 s with prompt width 384 + buckets [1024,1536,3072,4096,4480] (integ-p384; '
    'generation 220.2 s, warm optimizer update 50.8 -> 44.0 s). First rollout step has ~3 extra compiles (16-row '
    'prefill, ring loop per pool size). Peak HBM 81.8 / 95.7 GiB (was 79.8).')
dr = P['decision_record']
dr['optimization_2026_10_13'] = {
    'at': '2026-10-13',
    'by': 'user',
    'decisions': [
        'continuous batching chosen for generation (2026-10-12)',
        'correctness benches (correctness3, c4) run before any merge (2026-10-12)',
        'held-out eval keeps prompt width 1024; stop optimizing; prepare the merge (2026-10-13)',
    ],
    'evidence': ['analysis/cb-sim', 'analysis/cb-bench', 'analysis/cb-check/RESULTS.md', 'analysis/integ-cb/RESULTS.md',
                 'analysis/integ-p384/RESULTS.md', 'analysis/bucket-bench', 'analysis/pad-sim',
                 'analysis/c4cb', 'analysis/c4p384', 'analysis/correctness3', 'analysis/cb-cpu',
                 'analysis/reviews/review5-cb-fable.md', 'analysis/reviews/review5-cb-codex.log',
                 'analysis/reviews/review6-cb-evidence-fable.md', 'analysis/reviews/review6-cb-evidence-codex-summary.md'],
    'stop_rule': 'remaining ideas (admission-prefill vision padding ~5% of generation, micro-batch 4, mesh layout, '
                 'compile time) at or below the ~5%-per-phase bar; user stopped optimization 2026-10-13',
    'open_items': [],
}
if len(sys.argv) > 1:
  extra = json.loads(Path(sys.argv[1]).read_text())
  dr['optimization_2026_10_13']['open_items'] = extra.get('open_items', [])
  dr['optimization_2026_10_13']['evidence_results'] = extra.get('evidence_results', {})
(S / 'protocol-train.json').write_text(json.dumps(P, indent=1, sort_keys=True) + '\n')
(S / 'protocol-train.sha256').write_text(sha(S / 'protocol-train.json') + '\n')

# 7. Diff vs live + hash listing.
out = subprocess.run(['diff', '-ruN', '--exclude=__pycache__', '--exclude=*.egg-info', '--exclude=.ruff_cache', '--exclude=.git',
                      str(R / 'source'), str(S / 'source')], capture_output=True, text=True).stdout
for f in ['config-train.yaml', 'launch_worker_train.sh', 'protocol-train.json', 'protocol-train.sha256',
          'test_preflight.py']:
  out += subprocess.run(['diff', '-u', str(R / f), str(S / f)], capture_output=True, text=True).stdout
(D / 'merge.diff').write_text(out)
changed = ['source/' + f for f in CODE + NEW_TESTS] + ['config-train.yaml', 'launch_worker_train.sh',
                                                        'protocol-train.json', 'protocol-train.sha256',
                                                        'test_preflight.py']
print(json.dumps({'dev_commit': DEV_COMMIT, 'parent_manifest': parent[:12],
                  'manifest': sha(S / 'protocol-train.json')[:12],
                  'files': {f: sha(S / f)[:12] for f in changed}}, indent=1))
