"""Stage the 2026-10-13 continuation (user): resume v3 from checkpoint 48 to 192 updates (4 passes over the 1,532 pool),
same geometry (256 answers/update, 1 update per rollout, dynamic sampling off, LR 2e-6). Agent choices: held-out eval every
16 updates after 48, checkpoints every 32 + final. Builds staged/ from the live files; live files untouched.
"""
import hashlib, json, shutil, subprocess
from pathlib import Path

R = Path('/home/rebecca/geo3k-8b-v3-v5p64-20261011')
D = R / 'analysis/cont192-20261013'
S = D / 'staged'
FILES = ['config-train.yaml', 'supervisor.py', 'launch_train.py', 'protocol-train.json', 'protocol-train.sha256',
         'test_preflight.py']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
TOTAL = 192
EVALS = [0, 8, 16, 24, 32, 40, 48] + list(range(64, TOTAL + 1, 16))
SAVES = [40, 48] + list(range(64, TOTAL + 1, 32))


def rep(text, old, new, what):
  assert text.count(old) == 1, f'{what}: {old!r} x{text.count(old)}'
  return text.replace(old, new)


if S.exists():
  shutil.rmtree(S)
S.mkdir(parents=True)
for f in FILES:
  shutil.copy2(R / f, S / f)

c = (S / 'config-train.yaml').read_text()
c = rep(c, '  max_steps: 48\n', f'  max_steps: {TOTAL}\n', 'config')
c = rep(c, '  every_n_steps: 40\n', '  every_n_steps: 32\n', 'config')
(S / 'config-train.yaml').write_text(c)

s = (S / 'supervisor.py').read_text()
s = rep(s, "SHARD='train-seed0';TOTAL=48;", f"SHARD='train-seed0';TOTAL={TOTAL};", 'supervisor')
# Continuation = a new Jobman shard of the same experiment (the 48-update shard train-seed0 is SUCCEEDED and cannot be
# claimed again; review 10). Its first launch resumes from the latest finished checkpoint (48); completion logic unchanged.
s = rep(s, "SHARD='train-seed0';", "SHARD='train-seed0-cont192';", 'supervisor')
old_receipt = (
    'rs=[x for x in b.list_blobs(prefix="{EXPERIMENT}/checkpoint-receipts/step-{TOTAL:06d}-")]\n'
    'assert rs,"no step-{TOTAL} receipt"\n')
new_receipt = (
    'rs=[x for x in b.list_blobs(prefix="{EXPERIMENT}/checkpoint-receipts/step-{TOTAL:06d}-")]\n'
    '# 2026-10-13 (review 10): an attempt that died after committing the final checkpoint but before uploading its\n'
    '# receipt resumes at TOTAL and skips the save, so the receipt would never appear. Recreate it from the finalized\n'
    '# checkpoint\'s own commit metadata (create-once upload); only reached after every worker SUCCEEDED and the final\n'
    '# evaluation summary above verified.\n'
    'if not rs:\n'
    '    import time\n'
    '    meta=json.loads(b.blob("{EXPERIMENT}/checkpoints/{TOTAL}/_CHECKPOINT_METADATA").download_as_text())\n'
    '    commit=meta.get("commit_timestamp_nsecs");assert commit,"step-{TOTAL} checkpoint not finalized"\n'
    '    rec=dict(experiment_id="{EXPERIMENT}",step={TOTAL},rollout_step={TOTAL},uri="gs://{BUCKET}/{EXPERIMENT}/checkpoints/{TOTAL}",commit_timestamp_nsecs=commit,manifest_sha256="{manifest}",attempt=None,recorded_at=time.time(),restore_verified=False,recovered_by="supervisor.verify_completion")\n'
    '    nb=b.blob("{EXPERIMENT}/checkpoint-receipts/step-{TOTAL:06d}-"+str(commit)+".json")\n'
    '    if not nb.exists():nb.upload_from_string(json.dumps(rec),content_type="application/json",if_generation_match=0)\n'
    '    rs=[nb]\n'
    'assert rs,"no step-{TOTAL} receipt"\n')
s = rep(s, old_receipt, new_receipt, 'supervisor receipt recovery')
(S / 'supervisor.py').write_text(s)

lt = (S / 'launch_train.py').read_text()
lt = rep(lt, 'total_units=48,', f'total_units={TOTAL},', 'launch_train')
lt = rep(lt, "SHARD='train-seed0'\n", "SHARD='train-seed0-cont192'\n", 'launch_train')
(S / 'launch_train.py').write_text(lt)

p = (S / 'test_preflight.py').read_text()
p = rep(p, "c['training']['max_steps']==48", f"c['training']['max_steps']=={TOTAL}", 'preflight')
p = rep(p, "assert (T['prompts_per_host'],T['prompts_per_update'],T['rollout_batches'],T['optimizer_updates'])==(4,32,48,48)",
        f"assert (T['prompts_per_host'],T['prompts_per_update'],T['rollout_batches'],T['optimizer_updates'])==(4,32,{TOTAL},{TOTAL})", 'preflight')
p = rep(p, "assert P2['evaluation']['batches']==[0,8,16,24,32,40,48]", "assert P2['evaluation']['batches']==" + str(EVALS).replace(' ', ''), 'preflight')
p = rep(p, "and c['checkpoint']['every_n_steps']==40 and", "and c['checkpoint']['every_n_steps']==32 and", 'preflight')
p = rep(p, "_S.TOTAL==48", f"_S.TOTAL=={TOTAL}", 'preflight')
p = rep(p, "==c['checkpoint']['every_n_steps']==40", "==c['checkpoint']['every_n_steps']==32", 'preflight')
p = p.replace("shard_id='train-seed0',", "shard_id='train-seed0-cont192',")
assert p.count("shard_id='train-seed0-cont192',") >= 3 and "shard_id='train-seed0'," not in p
p = rep(p, "\nif __name__=='__main__':\n", """

def test_verify_completion_code_recovers_missing_final_receipt():
    # 2026-10-13 (review 10): the remote check recreates a missing final receipt from the finalized checkpoint metadata.
    import supervisor as S
    saved=S.remote_python;seen=[]
    S.remote_python=lambda w,code,timeout=90:seen.append(code) or _R(1,'')
    try:
        try:S.verify_completion()
        except RuntimeError:pass
    finally:S.remote_python=saved
    assert len(seen)==8 and 'recovered_by' in seen[0] and '_CHECKPOINT_METADATA' in seen[0]
    compile(seen[0],'verify_completion','exec')

if __name__=='__main__':
""", 'preflight')
(S / 'test_preflight.py').write_text(p)

P = json.loads((S / 'protocol-train.json').read_text())
P['parent_manifest_sha256'] = (R / 'protocol-train.sha256').read_text().strip()
P['training'].update(rollout_batches=TOTAL, optimizer_updates=TOTAL, passes_over_train=round(TOTAL * 32 / 1532, 4))
P['train_order']['used'] = (f'first {TOTAL * 32} entries ({TOTAL} rollout batches x 32 prompts): 4 passes over the 1,532 '
                            'kept questions + the first 16 of pass 5; each optimizer update = one contiguous 32-prompt slice')
P['evaluation']['batches'] = EVALS
P['evaluation']['note'] = ('greedy 4096-token held-out eval at prompt width 1024: every 8 updates through 48 (first '
                           'attempt), then every 16 updates to 192; the resumed attempt re-runs the eval at its restored '
                           'boundary (48) under the new manifest')
P['recovery']['save_every_optimizer_updates'] = 32
P['recovery']['saves'] = SAVES
P['recovery']['checkpoint_cadence'] = 'every 32 optimizer updates + final (192); 40 and 48 from the first attempt; max_to_keep 2'
P['decision_record']['continuation_2026_10_13'] = {
    'at': '2026-10-13', 'by': 'user',
    'decisions': ['continue v3 from checkpoint 48 for 4 passes in total (192 updates)'],
    'agent_choices': ['held-out eval every 16 updates after 48 (9 more evals)',
                      'checkpoints every 32 updates + final (more often than 40, given the v2 collapse after ~9 passes)',
                      'continuation runs as a new Jobman shard train-seed0-cont192 (registered by launch_train.py via '
                      'register_experiment_shards); its first launch resumes from the latest finished checkpoint (48); '
                      'Jobman lifecycle set back to ACTIVE; supervisor completion logic unchanged',
                      'orbax max_to_keep 2 kept (user decision): saving 64 deletes 40, 96 deletes 48',
                      'supervisor.verify_completion recreates a missing final receipt from the finalized checkpoint metadata (review 10)',
                      'guard unchanged: logp_mean < -0.92, held-out extraction failures > 197 (user)'],
    'first_attempt': 'e78ceaa6: 48 updates, held-out 350, 338, 354, 377, 364, 361, 356/601 at 0..48; checkpoints 40, 48',
}
for f in ['config-train.yaml', 'supervisor.py', 'launch_train.py', 'test_preflight.py']:
  P['file_sha256'][f] = sha(S / f)
P['config_sha256'] = sha(S / 'config-train.yaml')
(S / 'protocol-train.json').write_text(json.dumps(P, indent=1, sort_keys=True) + '\n')
(S / 'protocol-train.sha256').write_text(sha(S / 'protocol-train.json') + '\n')
out = ''.join(subprocess.run(['diff', '-u', str(R / f), str(S / f)], capture_output=True, text=True).stdout
              for f in FILES)
(D / 'change.diff').write_text(out)
print(json.dumps({'parent': P['parent_manifest_sha256'][:12], 'manifest': sha(S / 'protocol-train.json')[:12],
                  'evals': EVALS, 'saves': SAVES}, indent=1))
