"""Continue the exclusive central preparation claim into a bounded GRPO smoke."""
import fcntl
import os
import json
import shlex
import time
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_assignments import request_lock
from launch_qwen_pair import atomic_text, sha256
import launch_central_rlzero_prepare
from launch_central_rlzero_prepare import launch as prep

ROOT = prep.ROOT
ATTEMPT = os.environ.get('RLZERO_SMOKE_ATTEMPT','r1')
if ATTEMPT not in {'r1','r2'}: raise ValueError('Unreviewed attempt')
JOB = 'gemma4-rlzero-central-grpo-smoke-'+ATTEMPT
CONFIG = 'rlzero_gemma_central_smoke_r2.yml' if ATTEMPT=='r2' else 'rlzero_gemma_central_smoke.yml'
RECEIPT = ROOT / (JOB + '-launch.json')
PROTOCOL = ROOT / 'protocol/gemma4-base-rlzero-west4-v1'
FILES = [ROOT / n for n in ('rlzero_train_entry.py', 'rlzero_correctness.py',
    CONFIG, 'rlzero_data_template.json', 'central_rlzero_smoke.sh')]


def main():
    if RECEIPT.exists():
        raise RuntimeError('Existing smoke launch receipt; inspect instead of duplicate')
    run_id = json.loads(prep.RECEIPT.read_text())['run_id']
    db = Database(); store = ExternalRuns(db)
    with (db.root / 'external-inference-controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = [r for r in store.rows() if r['state'] in prep.ACTIVE and
                (r['resource_id'] == prep.RUN['resource'] or r['experiment_id'] == prep.RUN['experiment'])]
        if len(rows) != 1 or rows[0]['run_id'] != run_id:
            raise RuntimeError('Exclusive preparation claim changed')
        run = rows[0]
        print('Verifying previous worker completion and checkpoint',flush=True)
        prior_job = 'gemma4-rlzero-central-grpo-smoke-r1' if ATTEMPT=='r2' else 'gemma4-rlzero-central-prepare-r1'
        state_test = 's["state"]=="FAILED" and s["exit_code"]==-6 and s["optimizer_step"] is None' if ATTEMPT=='r2' else 's["state"]=="SUCCEEDED" and s["exit_code"]==0'
        code = ('import json,sys; from pathlib import Path; s=json.loads(Path(sys.argv[1]).read_text()); '
                f'assert s["run_id"]=={run_id!r} and {state_test}; '
                'assert not Path("/proc/"+str(s["wrapper_pid"])).exists(); print("PREPARATION_COMPLETE",s["worker"])')
        prep.remote('worker=${HOSTNAME##*-w-}; python3 -c ' + shlex.quote(code) +
                    f' {ROOT}/{prior_job}.worker-$worker.status.json')
        prep.remote('/home/rebecca/grpo-gsm8k-runtime/venv/bin/python -c ' + shlex.quote(
            'import json; from google.cloud import storage; b=storage.Client().bucket("rebecca_central1"); '
            'b.reload(); assert b.location.upper()=="US-CENTRAL1"; '
            'm=json.loads(b.blob("afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-central-v1/0/_CHECKPOINT_METADATA").download_as_bytes()); '
            'assert m.get("item_handlers") and m.get("commit_timestamp_nsecs"); print("CHECKPOINT_COMMITTED")'), worker=0)
        print('Checkpoint committed; staging fixed smoke payload',flush=True)
        prep.remote('mkdir -p ' + str(PROTOCOL))
        for files, dest in ((FILES, ROOT), ([PROTOCOL/'train.parquet', PROTOCOL/'split-manifest.json'], PROTOCOL)):
            prep.checked('compute','tpus','tpu-vm','scp',*map(str, files),prep.RUN['tpu']+':'+str(dest)+'/',
                         '--project=vision-mix','--zone='+prep.RUN['zone'],'--worker=all','--quiet',timeout=600)
        hashes = {str(p): sha256(p) for p in FILES + [PROTOCOL/'train.parquet', PROTOCOL/'split-manifest.json']}
        checks = 'set -eu; ' + ''.join('test "$(sha256sum '+shlex.quote(p)+' | cut -d" " -f1)" = '+h+'; ' for p,h in hashes.items())
        prep.remote('bash -lc ' + shlex.quote(checks))
        print('Validating pinned schema, tokenizer, entry and overrides',flush=True)
        fixed_env = 'RLZERO_FIXED_KV_BLOCKS=256 ' if ATTEMPT=='r2' else ''
        prep.remote(fixed_env+'JAX_PLATFORMS=cpu /home/rebecca/grpo-gsm8k-runtime/venv/bin/python -c ' + shlex.quote(
            'import yaml; from maxtext.configs import pyconfig,types; '
            f'c=yaml.safe_load(open({str(ROOT/CONFIG)!r})); '
            'c.pop("base_config"); pyconfig._prepare_for_pydantic(c,config_class=types.RLConfig); assert "train_steps" not in c; '
            'assert c["train_micro_batch_size"]==2 and c["ici_fsdp_parallelism"]==16; '
            'assert c["rl"]["num_generations"]==8 and c["rollout_micro_batch_size"]==16; '
            'import sys; sys.path.insert(0,"'+str(ROOT)+'"); '
            'from types import SimpleNamespace; from transformers import AutoTokenizer; '
            'from rlzero_correctness import configure_plain_tokenizer; '
            't=AutoTokenizer.from_pretrained(c["tokenizer_path"]); c.setdefault("chat_template", ""); '
            'c["rl"]=SimpleNamespace(**c["rl"]); configure_plain_tokenizer(t,SimpleNamespace(**c)); '
            'import os,runpy; os.environ.update(JOB_ID="central-rlzero-import-preflight",GRPO_WORKER="0",RLZERO_PROFILE="central-smoke"); '
            f'runpy.run_path({str(ROOT/"rlzero_train_entry.py")!r},run_name="import_preflight"); '
            'print("PINNED_SCHEMA_PLAIN_TOKENIZER_AND_ENTRY_IMPORT_VALIDATED")'), worker=0)
        with request_lock(db.root):
            print('Verifying all eight workers and devices idle',flush=True)
            idle = prep.verify_central_idle(db)
            detail = {'tracking': {'schema_version':1,'root':str(ROOT),'job_id':JOB,
                'config_name':CONFIG,'total_steps':1,'wandb_project':'gsm8k-grpo-maxtext-tunix','wandb_run_name':JOB},
                'framework':'maxtext-tunix-nonpathways','phase':'launching-grpo-smoke',
                'production_updates_authorized':225,'baseline_deferred_by_user':True,'payload_sha256':hashes}
            store.observe(run['claim_token'],'UNKNOWN',detail=json.dumps(detail))
            atomic_text(RECEIPT,json.dumps({'run_id':run_id,'job_id':JOB,'phase':'launching',
                'workers':8,'idle_evidence':idle,'payload_sha256':hashes,'created_at':time.time()},indent=2)+'\n')
        command = ('set -eu; worker=${HOSTNAME##*-w-}; test "$worker" -ge 0; test "$worker" -lt 8; '
            f'mkdir {ROOT}/{JOB}.worker-$worker.launch-once; '
            f'nohup env TPU_NAME={prep.RUN["tpu"]} TPU_ZONE=us-central1-b TPU_WORKER_COUNT=8 '
            f'TPU_ACCELERATOR=v6e-32 JOB_ID={JOB} GRPO_WORKER=$worker '
            f'python3 {ROOT}/tracked_entry.py --log {ROOT}/{JOB}.worker-$worker.log '
            f'--status {ROOT}/{JOB}.worker-$worker.status.json --run-id {run_id} --job-id {JOB} '
            f'--worker $worker --total-steps 1 --wandb-project gsm8k-grpo-maxtext-tunix --wandb-run-name {JOB} '
            f'-- bash {ROOT}/central_rlzero_smoke.sh >/dev/null 2>&1 </dev/null &')
        print('Dispatching tracked smoke workers',flush=True)
        prep.remote('bash -lc ' + shlex.quote(command))
        print('GRPO_SMOKE_DISPATCHED ' + run_id, flush=True)


if __name__ == '__main__':
    main()
