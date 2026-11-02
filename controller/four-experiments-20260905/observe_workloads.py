"""Read exact worker logs/processes into Jobman; never change cloud resources."""
import concurrent.futures
import json
import shlex
import subprocess
import time
from jobman.database import Database

TPU_USER = 'rebecca'  # login and home on the TPUs, whichever controller account runs this
ROOT = f'/home/{TPU_USER}/four-experiments-20260905'
TARGETS = [
    ('qwen3vl-2b-grpo-20260904', 'rebecca-jobman-refresh-extra-east5b-v6e8-x2-20260905-r1-1', 'geo3k', 0),
    ('olmo3-posttraining8k-step20-aime2022-2025-seed0-20260905', 'rebecca-jobman-olmo3-v6e8-retry4-east5b-20260826-3', 'olmo', 20),
    ('olmo3-posttraining8k-step40-aime2022-2025-seed0-20260905', 'rebecca-jobman-olmo3-v6e8-retry4-east5b-20260826-1', 'olmo', 40),
]
PROBE = r'''
import json, re, subprocess, time
from pathlib import Path
root=Path(ROOT)
processes=[]
for proc in Path('/proc').iterdir():
    if not proc.name.isdecimal(): continue
    try: args=(proc/'cmdline').read_bytes().decode().split('\0')
    except (OSError, UnicodeError): continue
    if any(a.endswith('/prefetch_model.py') or a.endswith('/run_checkpoint.py') for a in args):
        if any(str(root/'olmo') in a for a in args): processes.append(args)
    elif len(args)>2 and args[1:3]==['-m','qwen3vl.grpo']:
        if any(str(root/'geo3k') in a for a in args): processes.append(args)
def tail(path):
    try:
        with path.open('rb') as f:
            f.seek(0,2); f.seek(max(0,f.tell()-131072)); return f.read().decode(errors='replace')
    except FileNotFoundError: return ''
if KIND=='olmo':
    logs=root/'olmo'/f'step-{STEP}'/'logs'
    log=tail(logs/'seed-0-corrected.log')
    # A log may quote an old/partial completion. Require the canonical result
    # manifest and exact experiment identity, using one local metadata read.
    revision={20:'3fe7c5882eb3b978b1b1fae021a1f8a0186e5654',40:'1dae65b0c77415649320b8e1cef1f1adc8173cac'}[STEP]
    result_path=root/'olmo'/f'step-{STEP}'/'outputs-corrected'/'seed-0'/'finalize'/'protocol-manifest.json'
    expected=dict(complete=True,checkpoint_step=STEP,seed=0,
        model=f'dureduck/Olmo-3-7B-PostTraining8K-SFT-step-{STEP}',model_revision=revision,
        protocol=f'olmo3-posttraining8k-step{STEP}-aime2225-tailsft-v1',
        aime_dataset_revision='73e1eba765ad5847cdb5d1e2e7aaf7b22b585798',
        request_count=3840,sample_count=120)
    try: manifest=json.loads(result_path.read_text())
    except (FileNotFoundError,json.JSONDecodeError): manifest={}
    complete=isinstance(manifest,dict) and all(type(manifest.get(k)) is type(v) and manifest.get(k)==v for k,v in expected.items())
    cached_predictions=None
    # Discover the exact generation identity from this evaluator's log, then
    # stat deterministic chunk names. Never list a bucket or a mounted prefix.
    saved=re.findall(r'Saved \d+ generated requests to (\S+)/predictions-\d{6}\.jsonl',log)
    if saved:
        checkpoint=Path(saved[-1]).resolve()
        allowed=root/'olmo'/f'step-{STEP}'/'checkpoints-corrected'/'seed-0'
        if checkpoint.is_relative_to(allowed.resolve()):
            fs=subprocess.check_output(['findmnt','-T',str(checkpoint),'-n','-o','FSTYPE'],text=True).strip()
            if fs not in {'ext4','xfs','btrfs','overlay','tmpfs'}:
                raise RuntimeError('Refusing prediction metadata inspection on non-local filesystem')
            cached=json.loads((checkpoint/'manifest.json').read_text())
            identity=cached.get('checkpoint_identity',{})
            if (cached.get('request_count')==3840 and identity.get('model_revision')==revision
                and type(identity.get('generation_seed')) is int and identity['generation_seed']==0
                and identity.get('olmo3_fp32_rmsnorm_compatibility_patch')=='easydel-0.3-olmo3-rmsnorm-fp32-20260818-v1'):
                chunks=cached['chunks']
                if len(chunks)<=3840 and sum(map(len,chunks))==3840:
                    cached_predictions=sum(len(indices) for number,indices in enumerate(chunks)
                        if (checkpoint/f'predictions-{number:06d}.jsonl').is_file())
    if complete: phase='completed'
    elif any(any(a.endswith('/prefetch_model.py') for a in p) for p in processes): phase='downloading-public-hf-checkpoint'
    elif processes: phase='evaluation-process-running'
    else: phase='needs-attention-no-live-evaluator'
else:
    log=tail(root/'geo3k'/'bootstrap.log')
    restore_log=tail(root/'geo3k'/'restore-validation.log')
    production_log=tail(root/'geo3k'/'full-batch-batched-validation.log')
    complete=False
    if 'GEO3K_FULL_PRODUCTION_BATCH_VALIDATED' in production_log: phase='production-batch-validated-awaiting-storage-approval'
    elif any('training.max_steps=4' in p for p in processes): phase='production-batch-validation-running'
    elif 'GEO3K_FULL_STATE_RESTORE_VALIDATED' in restore_log: phase='training-and-restore-validated-production-not-started'
    elif 'GEO3K_TWO_STEP_VALIDATION_COMPLETE' in log and processes: phase='full-state-restore-validation-running'
    elif 'GEO3K_TWO_STEP_VALIDATION_COMPLETE' in log: phase='validation-passed-production-not-started'
    elif processes: phase='geo3k-two-step-validation-running'
    else: phase='needs-attention-no-live-grpo'
    updates=re.findall(r'optimizer_step=(\d+) loss=',production_log)
    optimizer_updates=int(updates[-1]) if updates else 0
print(json.dumps(dict(observed_at=time.time(),phase=phase,complete=complete,pids_count=len(processes),
    optimizer_updates=optimizer_updates if KIND!='olmo' else None,
    cached_predictions=cached_predictions if KIND=='olmo' else None)))
'''

def observe(target):
    experiment, tpu, kind, step = target
    # The recovery controller follows the current owner, which may no longer
    # be this historical TPU. Do not overwrite it with fixed-target probes.
    if kind in {'olmo','geo3k'}:
        from jobman.external import ExternalRuns
        if ExternalRuns(Database()).rows(experiment):
            print(experiment, 'observed by its external workload controller', flush=True)
            return
    code = f'ROOT={ROOT!r}; KIND={kind!r}; STEP={step!r}\n' + PROBE
    result = subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',f'{TPU_USER}@{tpu}',
        '--project=vision-mix','--zone=us-east5-b','--worker=0',
        '--command=python3 -c ' + shlex.quote(code)],capture_output=True,text=True,timeout=65)
    if result.returncode: raise RuntimeError(f'{experiment}: SSH failed ({result.returncode})')
    observation = json.loads(result.stdout.strip().splitlines()[-1])
    db = Database()
    db.record_workload_heartbeat(experiment,job_id=None,phase=observation['phase'],
        completed_units=3840 if observation['complete'] else (observation['cached_predictions'] if kind=='olmo' else (observation['optimizer_updates'] if 'production-batch' in observation['phase'] else None)),
        total_units=3840 if kind=='olmo' else (4 if 'production-batch' in observation['phase'] else 2),
        observed_at=observation['observed_at'],
        detail=f'Fresh exact worker-log/process observation on {tpu}; matching live processes={observation["pids_count"]}. A live evaluator may still be initializing/compiling; capacity holds do not prove generation progress.')
    if observation['complete']:
        db.set_experiment_lifecycle(experiment,'COMPLETED',note='Canonical corrected seed-0 final manifest matches pinned model, dataset, checkpoint, protocol and full result counts.')
    print(experiment, observation, flush=True)

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(observe,target) for target in TARGETS]
        for future in futures:
            try: future.result()
            except Exception as error:
                # Failed probes never renew last-known workload observations.
                print(str(error),flush=True)
