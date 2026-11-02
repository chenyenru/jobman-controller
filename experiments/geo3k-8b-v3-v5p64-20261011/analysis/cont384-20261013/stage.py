"""Stage the 2026-10-13 continuation (user): resume v3 from checkpoint 192 to 384 updates (8 passes over the 1,532 pool),
same geometry and settings (256 answers/update, LR 2e-6, eval every 16, checkpoints every 32 + final, guard 197/-0.92).
New Jobman shard train-seed0-cont384 (train-seed0-cont192 is SUCCEEDED). Builds staged/ from the live files.
"""
import hashlib, json, shutil, subprocess
from pathlib import Path

R = Path('/home/rebecca/geo3k-8b-v3-v5p64-20261011')
D = R / 'analysis/cont384-20261013'
S = D / 'staged'
FILES = ['config-train.yaml', 'supervisor.py', 'launch_train.py', 'protocol-train.json', 'protocol-train.sha256',
         'test_preflight.py']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
OLD, TOTAL = 192, 384
OLD_SHARD, SHARD = 'train-seed0-cont192', 'train-seed0-cont384'


def rep(text, old, new, what):
  assert text.count(old) == 1, f'{what}: {old!r} x{text.count(old)}'
  return text.replace(old, new)


if S.exists():
  shutil.rmtree(S)
S.mkdir(parents=True)
for f in FILES:
  shutil.copy2(R / f, S / f)
P0 = json.loads((R / 'protocol-train.json').read_text())
EVALS = P0['evaluation']['batches'] + list(range(OLD + 16, TOTAL + 1, 16))
SAVES = P0['recovery']['saves'] + list(range(OLD + 32, TOTAL + 1, 32))

c = (S / 'config-train.yaml').read_text()
c = rep(c, f'  max_steps: {OLD}\n', f'  max_steps: {TOTAL}\n', 'config')
(S / 'config-train.yaml').write_text(c)

s = (S / 'supervisor.py').read_text()
s = rep(s, f"SHARD='{OLD_SHARD}';TOTAL={OLD};", f"SHARD='{SHARD}';TOTAL={TOTAL};", 'supervisor')
(S / 'supervisor.py').write_text(s)

lt = (S / 'launch_train.py').read_text()
lt = rep(lt, f'total_units={OLD},', f'total_units={TOTAL},', 'launch_train')
lt = rep(lt, f"SHARD='{OLD_SHARD}'\n", f"SHARD='{SHARD}'\n", 'launch_train')
(S / 'launch_train.py').write_text(lt)

p = (S / 'test_preflight.py').read_text()
p = rep(p, f"c['training']['max_steps']=={OLD}", f"c['training']['max_steps']=={TOTAL}", 'preflight')
p = rep(p, f"(4,32,{OLD},{OLD})", f"(4,32,{TOTAL},{TOTAL})", 'preflight')
p = rep(p, "assert P2['evaluation']['batches']==" + str(P0['evaluation']['batches']).replace(' ', ''),
        "assert P2['evaluation']['batches']==" + str(EVALS).replace(' ', ''), 'preflight')
p = rep(p, f"_S.TOTAL=={OLD}", f"_S.TOTAL=={TOTAL}", 'preflight')
p = p.replace(f"shard_id='{OLD_SHARD}',", f"shard_id='{SHARD}',")
assert p.count(f"shard_id='{SHARD}',") >= 3 and f"shard_id='{OLD_SHARD}'," not in p
(S / 'test_preflight.py').write_text(p)

P = json.loads((S / 'protocol-train.json').read_text())
P['parent_manifest_sha256'] = (R / 'protocol-train.sha256').read_text().strip()
P['training'].update(rollout_batches=TOTAL, optimizer_updates=TOTAL, passes_over_train=round(TOTAL * 32 / 1532, 4))
P['train_order']['used'] = (f'first {TOTAL * 32} entries ({TOTAL} rollout batches x 32 prompts): 8 passes over the 1,532 '
                            'kept questions + the first 32 of pass 9; each optimizer update = one contiguous 32-prompt slice')
P['evaluation']['batches'] = EVALS
P['evaluation']['note'] = P0['evaluation']['note'] + f'; continued to {TOTAL} (eval every 16 updates)'
P['recovery']['saves'] = SAVES
P['recovery']['checkpoint_cadence'] = (f'every 32 optimizer updates + final ({TOTAL}); earlier saves from previous attempts; '
                                       'max_to_keep 2')
P['decision_record']['continuation_384_2026_10_13'] = {
    'at': '2026-10-13', 'by': 'user',
    'decisions': [f'continue v3 from checkpoint {OLD} to {TOTAL} updates in total (8 passes)'],
    'agent_choices': [f'new Jobman shard {SHARD} ({OLD_SHARD} SUCCEEDED); first launch resumes from checkpoint {OLD}',
                      'settings unchanged: eval every 16, checkpoints every 32 + final, max_to_keep 2, guard 197/-0.92'],
    'previous_attempt': '25fad8d0: updates 48-192; held-out 356, 379, 381, 389, 392, 410, 408, 405, 397, 422/601 at 48..192',
}
for f in ['config-train.yaml', 'supervisor.py', 'launch_train.py', 'test_preflight.py']:
  P['file_sha256'][f] = sha(S / f)
P['config_sha256'] = sha(S / 'config-train.yaml')
(S / 'protocol-train.json').write_text(json.dumps(P, indent=1, sort_keys=True) + '\n')
(S / 'protocol-train.sha256').write_text(sha(S / 'protocol-train.json') + '\n')
(D / 'change.diff').write_text(''.join(subprocess.run(['diff', '-u', str(R / f), str(S / f)], capture_output=True,
                                                      text=True).stdout for f in FILES))
print(json.dumps({'parent': P['parent_manifest_sha256'][:12], 'manifest': sha(S / 'protocol-train.json')[:12],
                  'last_evals': EVALS[-4:], 'last_saves': SAVES[-3:]}))
