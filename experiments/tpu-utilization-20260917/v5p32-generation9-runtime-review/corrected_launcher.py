"""One corrected diagnostic using existing launcher gates and separate state.

Default is read-only preflight. --launch may claim/stage/dispatch only the exact
same-region slot. No trust bootstrap, old marker reset, or automatic runtime retry.
"""
import argparse,fcntl,json,sys,time
from pathlib import Path
from corrected_attempt import prepare
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/rebecca/grpo-gsm8k-20260912/v5p32-auto-20260917')
import recovery
launch=recovery.launch
OLD_DIR=launch.STATE_DIR
NEW_DIR=Path('/home/rebecca/.local/state/gemma-v5p32-parity-corrected-20260917')
MANIFEST=ROOT/'corrected-launch-manifest.candidate.json'


def main(execute=False):
    from jobman.database import Database
    from jobman.external import ExternalRuns
    with (OLD_DIR/'v5p-selection.lock').open('a') as selection:
        fcntl.flock(selection,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (OLD_DIR/'controller.lock').open('a') as old_lock:
            fcntl.flock(old_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            old=json.loads((OLD_DIR/'status.json').read_text())
            db=Database();runs=ExternalRuns(db).rows(launch.EXPERIMENT)
            if (NEW_DIR/'status.json').exists():
                state=json.loads((NEW_DIR/'status.json').read_text())
                if state.get('run_id'):
                    print(json.dumps({'state':'EXISTING_CORRECTED_ATTEMPT','run_id':state['run_id'],'phase':state['phase'],'action':'Inspect existing attempt; this entry never redispatches'}));return
            receipt=prepare(old,runs,old['worker_evidence'],MANIFEST,now=time.time())
            identity=db.resource_observation_identity(recovery.RESOURCE)
            if not identity:raise RuntimeError('Exact replacement slot has no identity')
            recovery.validate_scope(identity)
            node=launch.describe(identity)
            if node['id']==old['cloud_node_id']:raise RuntimeError('Old failed physical node must not be reused by this replacement path')
            launch._known_host_aliases(node,4,launch.HOSTS)
            if not execute:
                print(json.dumps({'state':'PREFLIGHT_PASSED','identity':identity,'automatic_launch':False}));return
            # Recovery configure pins slot, region, topology and recipe. Retain
            # old state and dispatch marker; all mutable launch records are new.
            recovery.configure(identity)
            launch.STATE_DIR=NEW_DIR;launch.STATE=NEW_DIR/'status.json';launch.MANIFEST=MANIFEST
            launch.trust=lambda ident,current:launch._known_host_aliases(current,4,launch.HOSTS)
            NEW_DIR.mkdir(parents=True,exist_ok=True)
            if not launch.STATE.exists():
                launch.save({},'WAITING_FOR_CAPACITY',retired_run_ids=receipt['retired_run_ids'],correction_manifest_sha256=receipt['candidate_manifest_sha256'])
            launch.main()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true');args=parser.parse_args()
    try:main(args.launch)
    except Exception as error:
        print(json.dumps({'state':'BLOCKED','error':str(error),'automatic_launch':False}));sys.exit(1)
