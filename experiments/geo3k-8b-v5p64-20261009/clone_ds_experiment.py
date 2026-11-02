"""Create the dynamic-sampling experiment directory from the baseline (local controller only).

New experiment qwen3vl-8b-geo3k-ds-v5p64-20261010: same protocol as the baseline except
rollout.dynamic_sampling_rounds=2 (fill with zero-variance groups), 160 optimizer steps,
an 80-batch data order (first 60 batches identical to the baseline order), its own GCS prefix,
W&B run names, supervisor unit and Jobman experiment. Source = dev-paged/source.
"""
import hashlib,json,random,re,shutil,sys
from pathlib import Path
import yaml

OLD=Path('/home/rebecca/geo3k-8b-v5p64-20261009');NEW=Path('/home/rebecca/geo3k-8b-ds-v5p64-20261010')
OLD_EXP='qwen3vl-8b-geo3k-v5p64-20261009';NEW_EXP='qwen3vl-8b-geo3k-ds-v5p64-20261010'
TOTAL=160;ROUNDS=2;BATCHES=TOTAL//4*ROUNDS  # 4 optimizer updates per rollout, ROUNDS data batches per rollout
assert not NEW.exists(),'refusing to overwrite an existing experiment directory'
NEW.mkdir()
FILES=['control.py','supervisor.py','launch_train.py','launch_worker_train.sh','train_entry.py','train_worker.py',
       'config-train.yaml','checkpoint_archive.py','storage-test.json','test_preflight.py','watch_start.py','watch_eval.py','cloud.json']
def sub(text):
    text=text.replace(str(OLD),str(NEW)).replace('geo3k-8b-v5p64-20261009','geo3k-8b-ds-v5p64-20261010').replace(OLD_EXP,NEW_EXP)
    return text.replace('train-order-240.json','train-order-ds-160.json')
for f in FILES:
    (NEW/f).write_text(sub((OLD/f).read_text()))
for f in ['launch_worker_train.sh']:(NEW/f).chmod(0o755)

def edit(name,pairs):
    p=NEW/name;t=p.read_text()
    for a,b in pairs:
        assert t.count(a)>=1,(name,a);t=t.replace(a,b)
    p.write_text(t)
edit('supervisor.py',[("TOTAL=240","TOTAL=160"),("step-240 receipt","final-step receipt"),
    ('note=f"240 optimizer steps;','note=f"{TOTAL} optimizer steps (dynamic sampling);')])
edit('launch_train.py',[("total_units=240","total_units=160")])
edit('test_preflight.py',[("c['training']['max_steps']==240","c['training']['max_steps']==160 and c['rollout']['dynamic_sampling_rounds']==2"),
    ("optimizer_step=240,latest_durable_step=240","optimizer_step=160,latest_durable_step=160")])
edit('train_entry.py',[('fixed 60-batch data order','fixed 80-batch data order (2 per rollout: dynamic sampling)'),
    ('(first 10240 rows equal the parity order), 60 rollout batches','(first 30720 rows equal the baseline order), 80 data batches = 40 rollouts')])

# Data order: same generator as the baseline (Random(0) epoch permutations), extended.
rng=random.Random(0);order=[]
while len(order)<BATCHES*512:
    p=list(range(2101));rng.shuffle(p);order+=p
order=order[:BATCHES*512]
assert order[:30720]==json.loads((OLD/'train-order-240.json').read_text())
(NEW/'train-order-ds-160.json').write_text(json.dumps(order))
order_sha=hashlib.sha256((NEW/'train-order-ds-160.json').read_bytes()).hexdigest()

# Config.
c=yaml.safe_load((NEW/'config-train.yaml').read_text())
c['training']['max_steps']=TOTAL;c['rollout']['dynamic_sampling_rounds']=ROUNDS;c['data']['train_epochs']=20
(NEW/'config-train.yaml').write_text(yaml.safe_dump(c,sort_keys=False))

# Source = dev tree (paged decode off unless QWEN3VL_PAGED_DECODE=1; dynamic sampling via config).
shutil.copytree(OLD/'dev-paged'/'source',NEW/'source',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc'))

# Protocol.
P=json.loads((OLD/'protocol-train.json').read_text())
parent=hashlib.sha256((OLD/'protocol-train.json').read_bytes()).hexdigest()
P['experiment_id']=NEW_EXP;P['parent_manifest_sha256']=parent
P['phase']='GRPO training protocol with dynamic sampling (prepared; not launched)'
P['purpose']='Qwen3-VL-8B Geo3K GRPO with dynamic sampling (2 rounds, fill), matched-step comparison against the baseline stopped at step 160'
P['comparison']=('Matched optimizer steps against qwen3vl-8b-geo3k-v5p64-20261009 (baseline, no dynamic sampling, stopped at step 160 by user '
                 'decision 2026-10-10; held-out 348/601 at step 160). Everything except the sampling rule, data consumption and step count is unchanged.')
t=P['training'];t.update(optimizer_updates=TOTAL,rollout_batches=BATCHES,train_epochs_cap=20,passes_over_train=round(len(order)/2101,2),
    dynamic_sampling=dict(rounds=ROUNDS,generated_prompts_per_host=64*ROUNDS,kept_prompts_per_host=64,
        criterion='group total reward (answer+format mix + DAPO overlong) not constant across its 5 generations',
        selection='informative groups in generation order up to 64; shortfall filled with the earliest zero-variance groups; kept groups keep their original order',
        data='each rollout consumes 2 fixed 512-prompt data batches; resume skips restored_rollout_step*128 prompts per host',
        metrics='dynamic_sampling/* in W&B; dynamic_sampling/generated/* cover every generated completion (comparable to the baseline reward curves)',
        reference='never-give-up (arXiv 2609.13443) active sampling refills until full; this run uses a fixed 2-round budget with fill (user decision 2026-10-10)'))
P['train_order']=dict(file='train-order-ds-160.json',generator='Python Random(0) epoch permutations of 2101 rows; first 30720 identical to the baseline train-order-240.json',
    length=len(order),sha256=order_sha,baseline_order_sha256=P['train_order']['sha256'])
P['train_order_sha256']=order_sha
P['recovery']['checkpoint_uri']=f'gs://rebecca_central1/{NEW_EXP}/checkpoints'
P['recovery']['checkpoint_cadence']='every 80 optimizer updates; saves at 80 and 160; max_to_keep 2'
P['source_snapshot']='copy of /home/rebecca/geo3k-8b-v5p64-20261009/dev-paged/source (baseline source + length-aware paged decode, off by default + dynamic sampling)'
P['source_patches']['changes']=list(P['source_patches'].get('changes',[]))+[
    'dynamic sampling: rollout.dynamic_sampling_rounds (qwen3vl/grpo/dynamic_sampling.py, runner.py); CPU tests tests/dynamic_sampling_test.py',
    'paged decode attention (qwen3vl/paged_decode.py, model.py), enabled only with QWEN3VL_PAGED_DECODE=1; CPU tests tests/paged_decode_test.py']
P['decision_record']['dynamic_sampling']=dict(at='2026-10-10',by='user',value='2 rounds of 64 prompts per host, keep 64 groups preferring non-constant reward, fill shortfall with zero-variance groups',
    note='baseline stopped at 160 for a matched-step comparison; TPU available until Sunday 2026-10-11 night')
cfg_sha=hashlib.sha256((NEW/'config-train.yaml').read_bytes()).hexdigest();P['config_sha256']=cfg_sha
files={}
for f in sorted(P['file_sha256']):
    if (NEW/f).exists():files[f]=hashlib.sha256((NEW/f).read_bytes()).hexdigest()
    else:print('dropping hash for missing file',f)
for f in ['source/qwen3vl/grpo/dynamic_sampling.py','source/qwen3vl/paged_decode.py','source/qwen3vl/model.py','source/qwen3vl/grpo/runner.py','source/qwen3vl/grpo/config.py','train_entry.py','train_worker.py','supervisor.py','test_preflight.py']:
    files[f]=hashlib.sha256((NEW/f).read_bytes()).hexdigest()
P['file_sha256']=files
(NEW/'protocol-train.json').write_text(json.dumps(P,indent=1,sort_keys=True))
(NEW/'protocol-train.sha256').write_text(hashlib.sha256((NEW/'protocol-train.json').read_bytes()).hexdigest()+'\n')
print(json.dumps(dict(new=str(NEW),order_len=len(order),order_sha=order_sha,config_sha=cfg_sha,protocol_sha=(NEW/'protocol-train.sha256').read_text().strip(),files=len(files))))
