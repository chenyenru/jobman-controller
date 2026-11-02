"""Create the v2 experiment directory (local controller only) from the dynamic-sampling experiment.

v2 (user decision 2026-10-10): LR 3e-6 with 10-step linear warmup, clip-higher (0.2/0.28), token-mean loss,
no dynamic sampling, the 569 always-right training questions removed (pass rates from the baseline's
first 40 rollouts), 5 generations x 64 prompts per host, 240 optimizer steps, same held-out protocol.
"""
import hashlib,json,random,shutil
from pathlib import Path
import yaml

SRC=Path('/home/rebecca/geo3k-8b-ds-v5p64-20261010');NEW=Path('/home/rebecca/geo3k-8b-v2-v5p64-20261010')
SRC_EXP='qwen3vl-8b-geo3k-ds-v5p64-20261010';NEW_EXP='qwen3vl-8b-geo3k-v2-v5p64-20261010'
BASE_EXP='qwen3vl-8b-geo3k-v5p64-20261009'
TOTAL=240;BATCHES=TOTAL//4;ORDER='train-order-v2-240.json';EXCLUDED='train-excluded-always-right.json'
PASSRATE=Path('/tmp/claude-1006/-home-rebecca/ca737d3e-dddf-43a4-b7c1-8a8f3d60fd3b/scratchpad/passrate.json')
assert not NEW.exists(),'refusing to overwrite an existing experiment directory'
NEW.mkdir()
FILES=['control.py','supervisor.py','launch_train.py','launch_worker_train.sh','train_entry.py','train_worker.py',
       'config-train.yaml','checkpoint_archive.py','storage-test.json','test_preflight.py','watch_start.py','watch_eval.py','cloud.json']
def sub(text):
    return (text.replace('geo3k-8b-ds-v5p64-20261010','geo3k-8b-v2-v5p64-20261010').replace(SRC_EXP,NEW_EXP)
            .replace('train-order-ds-160.json',ORDER))
for f in FILES:(NEW/f).write_text(sub((SRC/f).read_text()))
(NEW/'launch_worker_train.sh').chmod(0o755)
def edit(name,pairs):
    p=NEW/name;t=p.read_text()
    for a,b in pairs:
        assert a in t,(name,a);t=t.replace(a,b)
    p.write_text(t)
edit('supervisor.py',[('TOTAL=160','TOTAL=240'),('optimizer steps (dynamic sampling);','optimizer steps (v2);')])
edit('launch_train.py',[('total_units=160','total_units=240')])
edit('test_preflight.py',[("c['training']['max_steps']==160 and c['rollout']['dynamic_sampling_rounds']==2",
    "c['training']['max_steps']==240 and c['rollout']['dynamic_sampling_rounds']==1 and c['training']['learning_rate']==3e-6 "
    "and c['training']['lr_warmup_steps']==10 and c['training']['clip_epsilon_high']==0.28 and c['training']['loss_aggregation']=='token-mean'"),
    ('optimizer_step=160,latest_durable_step=160','optimizer_step=240,latest_durable_step=240')])
edit('train_entry.py',[('fixed 80-batch data order (2 per rollout: dynamic sampling)','fixed 60-batch data order over the 1532 not-always-right questions'),
    ('(first 30720 rows equal the baseline order), 80 data batches = 40 rollouts','(Random(0) epoch permutations of the kept questions), 60 rollout batches')])

# Excluded questions: answered correctly in every sampled answer during the baseline's first 40 rollouts.
counts=json.loads(PASSRATE.read_text());assert len(counts)==2101
excluded=sorted(int(k) for k,(a,b) in counts.items() if b>0 and a==b)
kept=sorted(int(k) for k,(a,b) in counts.items() if not (b>0 and a==b))
assert len(excluded)==569 and len(kept)==1532 and min(b for a,b in counts.values())>=55
(NEW/EXCLUDED).write_text(json.dumps(dict(rule='baseline answers correct in every sample (k==n, n>=55) over its first 40 rollouts',
    source=f'{BASE_EXP} sample dumps (per-host samples/process_*.jsonl), 125440 answers',excluded=excluded,
    answers={str(i):counts[str(i)] for i in excluded})))
rng=random.Random(0);order=[]
while len(order)<BATCHES*512:
    p=list(kept);rng.shuffle(p);order+=p
order=order[:BATCHES*512]
(NEW/ORDER).write_text(json.dumps(order))
order_sha=hashlib.sha256((NEW/ORDER).read_bytes()).hexdigest();excl_sha=hashlib.sha256((NEW/EXCLUDED).read_bytes()).hexdigest()

c=yaml.safe_load((NEW/'config-train.yaml').read_text())
c['training'].update(max_steps=TOTAL,learning_rate=3e-6,lr_warmup_steps=10,clip_epsilon_low=0.2,clip_epsilon_high=0.28,loss_aggregation='token-mean')
c['rollout']['dynamic_sampling_rounds']=1;c['data']['train_epochs']=21
(NEW/'config-train.yaml').write_text(yaml.safe_dump(c,sort_keys=False))

shutil.copytree(SRC/'source',NEW/'source',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc'))

P=json.loads((SRC/'protocol-train.json').read_text())
parent=hashlib.sha256((SRC/'protocol-train.json').read_bytes()).hexdigest()
P['experiment_id']=NEW_EXP;P['parent_manifest_sha256']=parent
P['phase']='GRPO training protocol v2 (prepared; not launched)'
P['purpose']='Qwen3-VL-8B Geo3K GRPO v2: make held-out reward climb (higher LR, clip-higher, token-mean loss, always-right questions removed)'
P['comparison']=(f'References at matched optimizer steps: {BASE_EXP} (baseline, LR 1e-6, stopped at 160; held-out 348/601 at 160) and {SRC_EXP} '
    '(dynamic sampling, stopped at 96; held-out 343/601 at 80). v2 changes several settings at once (performance run, not an ablation). Held-out protocol unchanged.')
t=P['training'];t.update(optimizer_updates=TOTAL,rollout_batches=BATCHES,train_epochs_cap=21,passes_over_train=round(len(order)/len(kept),2))
t['dynamic_sampling']=dict(rounds=1,note='off in v2')
tt=t['training'];tt.update(lr=3e-6,lr_warmup_steps=10,lr_schedule='linear warmup over 10 optimizer steps, then constant',
    clip_ratio=0.2,clip_ratio_low=0.2,clip_ratio_high=0.28,loss_reduction='token-mean')
P['data_filter']=dict(file=EXCLUDED,sha256=excl_sha,excluded=len(excluded),kept=len(kept),
    rule='drop training questions answered correctly in every sampled answer (>=55 per question) in the baseline first 40 rollouts; always-wrong questions are kept')
P['train_order']=dict(file=ORDER,generator=f'Python Random(0) epoch permutations of the {len(kept)} kept question indices',length=len(order),sha256=order_sha)
P['train_order_sha256']=order_sha
P['recovery']['checkpoint_uri']=f'gs://rebecca_central1/{NEW_EXP}/checkpoints'
P['recovery']['checkpoint_cadence']='every 80 optimizer updates; saves at 80, 160 and 240; max_to_keep 2'
P['recovery']['saves']=[80,160,240]
P['performance']['semantics']='4096-token budget + DAPO soft overlong, 80-step checkpoints, eval protocol unchanged; v2 objective changes are recorded in training and decision_record.v2'
P['supervisor']['known_limitations'][2]=P['supervisor']['known_limitations'][2].replace('step-160','step-240')
P['source_snapshot']=f'copy of the {SRC_EXP} source (baseline source + paged decode off + dynamic sampling off in v2 + non-finite diagnostic)'
P['decision_record']['v2']=dict(at='2026-10-10',by='user',value='stop the dynamic-sampling run; v2 with LR 3e-6',
    agent_choices='10-step warmup, clip-higher 0.28, token-mean loss, drop always-right questions, 5 generations x 64 prompts/host, KL 0.01 kept, 240 steps',
    evidence='baseline KL-to-reference 0.0014 nats/token after 160 steps, PPO clip fraction 0.2%, importance ratio 1.00001; 27% of questions always right; wrong answers median 3697 tokens vs correct 529')
P['decision_record'].pop('dynamic_sampling',None)
P.pop('incidents',None)
P['diagnostics']=dict(env='QWEN3VL_DEBUG_NONFINITE=1',why='per-micro-step host sync; the dynamic-sampling run hit a step-1 NaN twice without it and never with it (suspected async race); read-only, same objective')
cfg_sha=hashlib.sha256((NEW/'config-train.yaml').read_bytes()).hexdigest();P['config_sha256']=cfg_sha
files={}
for f in sorted(P['file_sha256']):
    if (NEW/f).exists():files[f]=hashlib.sha256((NEW/f).read_bytes()).hexdigest()
    else:print('dropping hash for missing file',f)
files[EXCLUDED]=excl_sha
P['file_sha256']=files
(NEW/'protocol-train.json').write_text(json.dumps(P,indent=1,sort_keys=True))
(NEW/'protocol-train.sha256').write_text(hashlib.sha256((NEW/'protocol-train.json').read_bytes()).hexdigest()+'\n')
print(json.dumps(dict(new=str(NEW),kept=len(kept),excluded=len(excluded),order_len=len(order),epochs=round(len(order)/len(kept),2),
    protocol_sha=(NEW/'protocol-train.sha256').read_text().strip())))
