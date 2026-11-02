"""Continue the exclusive central preparation claim into a bounded GRPO smoke."""
from pathlib import Path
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
ATTEMPT = 'r2'
if ATTEMPT not in {'r1','r2'}: raise ValueError('Unreviewed attempt')
JOB = 'gemma4-rlzero-central-grpo-smoke-r3'
CONFIG = 'rlzero_gemma_central_smoke_r3.yml'
RECEIPT = Path('/home/rebecca/tpu-utilization-20260917/central-grpo-generation8-repaired-smoke-launch.json')
PROTOCOL = ROOT / 'protocol/gemma4-base-rlzero-west4-v1'
FILES = [ROOT / n for n in ('rlzero_train_entry_repaired.py', 'gemma_direct_sync_guard.py', 'gemma_rollout_cache_lifecycle.py', 'rlzero_correctness.py',
    CONFIG, 'rlzero_data_template.json', 'central_rlzero_smoke_repaired.sh')]


import sys,subprocess
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/home/rebecca/tpu-utilization-20260917')
import setup_central_grpo as current
from central_platform import source as platform_source
prep.RECEIPT=current.P/'central-grpo-setup-retry2.json'
prep.RUN.update(resource=current.RID,experiment='gemma4-26b-a4b-gsm8k-grpo-base-start-20260912-r1',tpu='rebecca-jobman-us-central1-b-v6e32-two--r650b513a6feed7e371b8',zone='us-central1-b')
def binding():
 i=Database().resource_observation_identity(current.RID);n=current.ExactTpuReader().describe(i)
 assert n['id']=='384943790597122421' and n['state']=='READY' and i['tpu_name']==prep.RUN['tpu']
 return i,n,current.t._known_host_aliases(n,8,current.t.HOSTS)
def remote(script,worker=None):
 i,n,a=binding()
 def one(w):return current.t.remote(n,a,w,script,600)
 if worker is not None:return one(worker)
 with ThreadPoolExecutor(max_workers=8) as pool:return list(pool.map(one,range(8)))
def checked(*args,**kwargs):
 assert args[:3]==('compute','tpus','tpu-vm') and args[3]=='scp'
 end=next(k for k,v in enumerate(args) if isinstance(v,str) and v.startswith(prep.RUN['tpu']+':'))
 dest=args[end].split(':',1)[1];files=[Path(v) for v in args[4:end]]
 specs=[{'source':str(v),'destination':str(Path(dest)/v.name),'sha256':sha256(v)} for v in files]
 i,n,a=binding()
 with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(lambda w:current.t.stage_worker(n,a,w,specs),range(8)))
def idle(db):
 i,n,a=binding();code=platform_source()
 def one(w):
  q={'index':w,'family':'vfio','devices_expected':4,'capacity_script_sha256':[]}
  return json.loads(current.t.remote(n,a,w,'sudo -n python3 -c '+shlex.quote(code)+' '+shlex.quote(json.dumps(q)),60))
 rows=[one(w) for w in range(8)]
 (current.P/'grpo-repaired-launch-idle.json').write_text(json.dumps({'at':time.time(),'workers':rows},indent=2)+'\n')
 assert all(x.get('device_idle') is True and not x.get('error') for x in rows)
 assert binding()[0]==i
 return {'identity':i,'node_id':n['id'],'workers':rows,'at':time.time()}
prep.remote=remote;prep.checked=checked;prep.verify_central_idle=idle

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
        prior_job = 'gemma4-rlzero-central-grpo-smoke-r2'
        state_test = 's["state"]=="FAILED" and s["exit_code"]==1'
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
            f'runpy.run_path({str(ROOT/"rlzero_train_entry_repaired.py")!r},run_name="import_preflight"); '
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
            f'-- bash {ROOT}/central_rlzero_smoke_repaired.sh >/dev/null 2>&1 </dev/null &')
        print('Dispatching tracked smoke workers',flush=True)
        prep.remote('bash -lc ' + shlex.quote(command))
        print('GRPO_SMOKE_DISPATCHED ' + run_id, flush=True)


if __name__ == '__main__':
    main()
