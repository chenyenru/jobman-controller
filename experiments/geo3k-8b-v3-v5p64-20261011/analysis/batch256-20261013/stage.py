"""Stage the 2026-10-13 batch change (user): 256 answers per optimizer update (32 prompts x 8), one update per rollout,
dynamic sampling off, 48 updates = one pass over the 1,532-question pool (+4 questions of the next pass).
Builds staged/ from the live experiment files (after merge-20261013); live files untouched. Prints changed hashes.
"""
import hashlib, json, shutil, subprocess
from pathlib import Path

R = Path('/home/rebecca/geo3k-8b-v3-v5p64-20261011')
D = R / 'analysis/batch256-20261013'
S = D / 'staged'
FILES = ['config-train.yaml', 'launch_worker_train.sh', 'train_entry.py', 'supervisor.py', 'launch_train.py',
         'protocol-train.json', 'protocol-train.sha256', 'test_preflight.py']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
EVAL_BATCHES = [0, 8, 16, 24, 32, 40, 48]


def rep(text, old, new, what):
  assert text.count(old) == 1, f'{what}: {old!r} x{text.count(old)}'
  return text.replace(old, new)


if S.exists():
  shutil.rmtree(S)
S.mkdir(parents=True)
for f in FILES:
  shutil.copy2(R / f, S / f)

# config
c = (S / 'config-train.yaml').read_text()
c = rep(c, '  prompts_per_process: 48\n', '  prompts_per_process: 4\n', 'config')
c = rep(c, '  batch_size: 64\n', '  batch_size: 32\n', 'config')
c = rep(c, '  prompt_micro_batch_size: 96\n', '  prompt_micro_batch_size: 32\n', 'config')
c = rep(c, '  max_steps: 240\n', '  max_steps: 48\n', 'config')
(S / 'config-train.yaml').write_text(c)

# launcher: the CB pool matches the 32 answers each host generates per rollout
l = (S / 'launch_worker_train.sh').read_text()
l = rep(l, 'export QWEN3VL_DECODE_CB_SLOTS=128 QWEN3VL_DECODE_CB_ADMIT=16 QWEN3VL_DECODE_CB_SEGMENT=32 QWEN3VL_DECODE_CB_MIN_SLOTS=32\n',
        '# 2026-10-13 batch change: 32 answers per host per rollout -> a 32-slot pool (128 slots would decode empty rows).\n'
        'export QWEN3VL_DECODE_CB_SLOTS=32 QWEN3VL_DECODE_CB_ADMIT=16 QWEN3VL_DECODE_CB_SEGMENT=32 QWEN3VL_DECODE_CB_MIN_SLOTS=16\n',
        'launcher')
(S / 'launch_worker_train.sh').write_text(l)

# train_entry: use the prefix of the fixed order (first pass + 4 of the next)
t = (S / 'train_entry.py').read_text()
t = rep(t, 'assert LOCAL%UPDATE_LOCAL==0 and len(order)==BATCHES*GLOBAL\n',
        '# 2026-10-13: 48 batches x 32 prompts use the first 1,536 entries of the order (one pass + 4 of the next).\n'
        'assert LOCAL%UPDATE_LOCAL==0 and len(order)>=BATCHES*GLOBAL\n', 'train_entry')
t = rep(t, 'prompt_dataset_target_real_samples=len(order)', 'prompt_dataset_target_real_samples=BATCHES*GLOBAL', 'train_entry')
t = rep(t, 'prompt_dataset_target_train_epochs=len(order)/POOL', 'prompt_dataset_target_train_epochs=BATCHES*GLOBAL/POOL', 'train_entry')
(S / 'train_entry.py').write_text(t)

# supervisor + launcher heartbeat totals
s = (S / 'supervisor.py').read_text()
s = rep(s, "SHARD='train-seed0';TOTAL=240;", "SHARD='train-seed0';TOTAL=48;", 'supervisor')
(S / 'supervisor.py').write_text(s)
lt = (S / 'launch_train.py').read_text()
lt = rep(lt, 'total_units=240,', 'total_units=48,', 'launch_train')
(S / 'launch_train.py').write_text(lt)

# preflight
p = (S / 'test_preflight.py').read_text()
p = rep(p, "c['training']['max_steps']==240", "c['training']['max_steps']==48", 'preflight')
p = rep(p, "c['rollout']['prompts_per_process']==48", "c['rollout']['prompts_per_process']==4", 'preflight')
p = rep(p, "c['training']['prompt_micro_batch_size']==96", "c['training']['prompt_micro_batch_size']==32", 'preflight')
p = rep(p, "c['rollout']['batch_size']==64", "c['rollout']['batch_size']==32", 'preflight')
p = rep(p, "QWEN3VL_DECODE_CB_SLOTS=128 QWEN3VL_DECODE_CB_ADMIT=16 QWEN3VL_DECODE_CB_SEGMENT=32 QWEN3VL_DECODE_CB_MIN_SLOTS=32",
        "QWEN3VL_DECODE_CB_SLOTS=32 QWEN3VL_DECODE_CB_ADMIT=16 QWEN3VL_DECODE_CB_SEGMENT=32 QWEN3VL_DECODE_CB_MIN_SLOTS=16", 'preflight')
p = rep(p, "    L=(R/'launch_worker_train.sh').read_text()\n",
        "    L=(R/'launch_worker_train.sh').read_text()\n"
        "    P2=json.loads((R/'protocol-train.json').read_text());T=P2['training']\n"
        "    assert (T['prompts_per_host'],T['prompts_per_update'],T['rollout_batches'],T['optimizer_updates'])==(4,32,48,48)\n"
        "    assert P2['evaluation']['batches']==[0,8,16,24,32,40,48] and c['rollout']['dynamic_sampling_rounds']==1\n"
        "    import supervisor as _S;assert _S.TOTAL==48\n", 'preflight')
p = rep(p, "state='SUCCEEDED',optimizer_step=240,latest_durable_step=240)", "state='SUCCEEDED',optimizer_step=S.TOTAL,latest_durable_step=S.TOTAL)", 'preflight')
p = rep(p, "state='SUCCEEDED',optimizer_step=236)", "state='SUCCEEDED',optimizer_step=S.TOTAL-4)", 'preflight')
p = rep(p, "# success flag without reaching 240 is not completion", "# success flag without reaching TOTAL is not completion", 'preflight')
(S / 'test_preflight.py').write_text(p)

# manifest
P = json.loads((S / 'protocol-train.json').read_text())
P['parent_manifest_sha256'] = (R / 'protocol-train.sha256').read_text().strip()
T = P['training']
T.update(prompts_per_host=4, prompts_per_update=32, global_prompts=32, answers_per_host_per_rollout=32,
         rollout_batches=48, optimizer_updates=48, passes_over_train=round(48 * 32 / 1532, 4), rollout_batch_size=32,
         rollout_chunks_per_host=1)
P['train_order']['used'] = ('first 1,536 entries (48 rollout batches x 32 prompts): all 1,532 kept questions once '
                            '(pass 1) + the first 4 of pass 2; each optimizer update = one contiguous 32-prompt slice')
P['evaluation']['batches'] = EVAL_BATCHES
P['evaluation']['note'] = ('greedy 4096-token held-out eval at prompt width 1024 every 8 optimizer updates (= rollout '
                           'batches) incl. step 0 and the final step 48 (7 evals); shapes held fixed within v3')
P['recovery']['checkpoint_cadence'] = 'every 40 optimizer updates + final (48); max_to_keep 2'
P['recovery']['saves'] = [40, 48]
P['decoding']['continuous_batching'] = P['decoding']['continuous_batching'].replace(
    'QWEN3VL_DECODE_CB_SLOTS=128 ADMIT=16 SEGMENT=32 MIN_SLOTS=32', 'QWEN3VL_DECODE_CB_SLOTS=32 ADMIT=16 SEGMENT=32 MIN_SLOTS=16 '
    '(2026-10-13 batch change; 128 / min 32 when each host generated 384 answers per rollout)')
assert 'SLOTS=32 ADMIT=16' in P['decoding']['continuous_batching']
P['recovery']['lost_progress_target'] = ('user decision 2026-10-11: checkpoints every 40 updates (~1 h); at ~90 s per '
                                         'update (2026-10-13 batch change) 40 updates is still ~1 h. A restart before '
                                         'step 40 begins from the original model.')
P['decision_record']['batch_2026_10_13'] = {
    'at': '2026-10-13', 'by': 'user',
    'decisions': ['256 answers per optimizer update (32 prompts x 8 generations), 1 update per rollout (on-policy)',
                  'dynamic sampling off', 'one pass over the data: 48 updates (1,532/32 = 47.9)', 'start the run'],
    'agent_choices': ['LR 2e-6 and 10 warmup steps kept (last user LR decision; asked twice, not changed)',
                      'held-out eval every 8 updates (7 evals) instead of every 5 rollout batches (11 evals)',
                      'checkpoint cadence kept at 40 + final',
                      'CB pool 32 slots / min 16 for 32 answers per host per rollout; rollout.batch_size 32 (one chunk)',
                      'vision caps unchanged (65536/65/65536 bound 32-row chunks; admissions pad 16 rows to 32768)'],
    'previous': '96 prompts x 8 = 768 answers per update, 4 updates per 384-prompt rollout, 240 updates (v2 time-budget '
                'choice; used by v3 attempts 08ea99c3 and 51eca75b)',
    'untested': 'first run of the 32-prompt geometry (1 chunk per host, 32-slot CB pool, 16 micro-steps per update); '
                'CB single-chunk dispatch is CPU-tested (tests/continuous_runtime_test.py)',
}
for f in ['config-train.yaml', 'launch_worker_train.sh', 'train_entry.py', 'supervisor.py', 'launch_train.py',
          'test_preflight.py']:
  P['file_sha256'][f] = sha(S / f)
P['config_sha256'] = sha(S / 'config-train.yaml')
(S / 'protocol-train.json').write_text(json.dumps(P, indent=1, sort_keys=True) + '\n')
(S / 'protocol-train.sha256').write_text(sha(S / 'protocol-train.json') + '\n')
out = ''
for f in FILES:
  out += subprocess.run(['diff', '-u', str(R / f), str(S / f)], capture_output=True, text=True).stdout
(D / 'change.diff').write_text(out)
print(json.dumps({'parent': P['parent_manifest_sha256'][:12], 'manifest': sha(S / 'protocol-train.json')[:12],
                  'files': {f: sha(S / f)[:12] for f in FILES}}, indent=1))
