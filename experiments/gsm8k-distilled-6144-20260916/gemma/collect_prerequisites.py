"""Collect actual SFT launch facts for initial and step-one restore smokes; never dispatch."""
import argparse,json,shlex,sys,time
from sft_transport import for_claim
from prepare_attempt import ROOT
from dispatch_smoke import request
from prerequisite_evidence import assemble
from checkpoint_lifecycle import atomic

REMOTE=r'''
import hashlib,json,pathlib,subprocess,sys,time
q=json.load(sys.stdin);root=pathlib.Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma');work=pathlib.Path('/home/rebecca/gemma4-cot6144-runtime')
a=json.loads((root/'saved-attempt.json').read_text());config=json.loads((root/'config-preflight.json').read_text());boot=pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()
if a!=q['attempt'] or a['restore_step'] not in (0,1) or config['run_id']!=a['run_id'] or config['restore_step']!=a['restore_step'] or config['boot_id']!=boot:raise ValueError('Preflight attempt or boot differs')
if time.time()-config['verified_at']>120:raise ValueError('Configuration proof expired; rerun bounded preflight')
if a['restore_step']==1:
 verified=q['restore_verification'];receipt=json.loads((root/'restore-receipt.json').read_text())
 if not 0<=time.time()-verified['verified_at']<=120:raise ValueError('Restore manifest verification expired')
 for key in ('run_id','worker','tpu_name','optimizer_step','recipe_hash','data_hash','manifest_uri','manifest_sha256'):
  if key not in receipt or receipt[key]!=verified['receipt'].get(key):raise ValueError('Staged restore receipt differs from verified durable index')
 if receipt['run_id']!=a['run_id'] or receipt['optimizer_step']!=1 or verified['receipt']['identity']!=a['identity']:raise ValueError('Restore identity or step differs')
 if receipt['recipe_hash']!=hashlib.sha256((root/'recipe.json').read_bytes()).hexdigest() or receipt['data_hash']!=json.loads((root/'data/manifest.json').read_text())['train_jsonl_sha256']:raise ValueError('Restore recipe or data differs')

manifest=(root/'payload-manifest.json').read_bytes();digest=hashlib.sha256(manifest).hexdigest()
if config['payload_manifest_sha256']!=digest or config['script_sha256']!=hashlib.sha256((root/'smoke_v6e8.sh').read_bytes()).hexdigest():raise ValueError('Configuration payload changed')
for name,record in json.loads(manifest)['files'].items():
 path=root/name
 if path.resolve()!=path or not path.is_relative_to(root) or path.stat().st_size!=record['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Payload file changed')
probe="import importlib.metadata,hashlib,json,pathlib,platform,importlib.util; p=pathlib.Path(importlib.util.find_spec('tunix').submodule_search_locations[0])/'sft/sharding_utils.py';print(json.dumps({'python':platform.python_version(),'distributions':{d.metadata['Name'].lower().replace('_','-'):d.version for d in importlib.metadata.distributions()},'patch_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}))"
actual=json.loads(subprocess.check_output([str(work/'venv/bin/python'),'-c',probe],text=True,timeout=30));expected=json.loads((root/'runtime-installed-provenance.json').read_text())
if actual['python']!=expected['python'] or actual['patch_sha256']!=expected['sharding_sha256']:raise ValueError('Runtime Python or patch differs')
for record in expected['distributions']:
 if actual['distributions'].get(record['name'].lower().replace('_','-'))!=record['version']:raise ValueError('Runtime version differs')
recipe=json.loads((root/'recipe.json').read_text())
if subprocess.check_output(['git','-C',str(work/'maxtext'),'rev-parse','HEAD'],text=True,timeout=15).strip()!=recipe['maxtext_revision']:raise ValueError('MaxText revision differs')
gcloud='/snap/bin/gcloud'
bucket=json.loads(subprocess.check_output([gcloud,'storage','buckets','describe','gs://rebecca_east5','--format=json'],text=True,timeout=30))
if bucket.get('location','').lower()!='us-east5':raise ValueError('Storage locality differs')
uri='gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/_CHECKPOINT_METADATA'
checkpoint=json.loads(subprocess.check_output([gcloud,'storage','objects','describe',uri,'--format=json'],text=True,timeout=30))
if not checkpoint.get('generation'):raise ValueError('Pinned base checkpoint metadata inaccessible')
# Existing worker credentials only. No secret is copied or returned.
auth=subprocess.run([str(work/'venv/bin/python'),'-c',"import wandb; viewer=wandb.Api(timeout=20).viewer; assert viewer is not None; print('AUTHENTICATED')"],capture_output=True,text=True,timeout=30)
if auth.returncode or auth.stdout.strip()!='AUTHENTICATED':raise ValueError('Worker W&B authentication failed')
base={'run_id':a['run_id'],'cloud_node_id':a['cloud_node_id'],'identity':a['identity'],'boot_id':boot,'verified_at':time.time()}
result={'config':dict(base,verified_at=config['verified_at'],full_config_checked=True,restore_step=a['restore_step'],resolved_config_sha256=config['resolved_sha256'],payload_manifest_sha256=digest),'runtime':dict(base,runtime_hashes_verified=True,resolved_config_sha256=config['resolved_sha256'],payload_manifest_sha256=digest),'storage':dict(base,region_local_checkpoint_verified=True,region='us-east5',bucket='rebecca_east5',base_metadata_uri=uri,base_metadata_generation=checkpoint['generation']),'auth':dict(base,wandb_authenticated=True,entity='yec01764',project='gemma4-gsm8k-distilled-sft'),'manifest':manifest.decode()}
if a['restore_step']==1:
 result['storage'].update(verified_at=q['restore_verification']['verified_at'],restore_receipt=q['restore_verification']['receipt'])
print(json.dumps(result))
'''

def main():
    from jobman.database import Database
    from jobman.external import ExternalRuns
    from jobman.board_probe import _worker_source
    sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
    from board_activity_observer import adapter_request
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-id',required=True);parser.add_argument('--restore-step',type=int,choices=(0,1),default=0);args=parser.parse_args()
    t=for_claim(args.run_id);a=json.loads((ROOT/'controller-attempts'/f'{args.run_id}-restore{args.restore_step}.json').read_text());request(a,t.binding)
    collection={'attempt':a}
    if args.restore_step:
        from collect_receipt import collect
        receipt=collect(a,ROOT/'controller-checkpoint-index.json')
        collection['restore_verification']={'receipt':receipt,'verified_at':time.time()}
    facts=json.loads(t.ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(collection),timeout=180))
    proof=json.loads(t.ssh('sudo -n python3 -c '+shlex.quote(_worker_source())+' '+shlex.quote(json.dumps({'index':0,'family':'vfio','devices_expected':8})),timeout=60))
    if proof.get('device_idle') is not True or proof.get('error'):raise ValueError('All-worker idleness not verified')
    db=Database();claim=next(r for r in ExternalRuns(db).rows() if r['run_id']==a['run_id']);adapter_request(claim,a['identity'])
    detail=json.loads(claim.get('detail') or '{}');tracking=detail.get('tracking',{})
    if tracking.get('root')!=str(ROOT) or tracking.get('workers')!=1 or tracking.get('identity')!=a['identity']:raise ValueError('Tracked observer binding differs')
    if t.check_current()!=t.binding:raise ValueError('Claim changed before evidence assembly')
    base=dict(run_id=a['run_id'],cloud_node_id=a['cloud_node_id'],identity=a['identity'],boot_id=proof['boot_id'])
    worker=dict(base,verified_at=proof['observed_at'],all_devices_idle=True,exclusive_claim=True)
    observer=dict(base,verified_at=time.time(),tracked_observer_registered=True)
    evidence=assemble(a,worker,facts['config'],facts['runtime'],facts['storage'],facts['auth'],observer,facts['manifest'],time.time())
    atomic(ROOT/'controller-attempts'/f'{args.run_id}-prerequisites{args.restore_step}.json',dict(evidence=evidence,facts=facts,worker=worker,observer=observer))
    q=request(a,t.binding);q['evidence']=evidence
    staging="""
import fcntl,json,pathlib,sys,time
q=json.load(sys.stdin);root=pathlib.Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma');sys.path.insert(0,str(root))
from launch_once import validate_binding
from check_prerequisites import validate
from checkpoint_lifecycle import atomic
with (root/'worker-launch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 a=json.loads((root/'saved-attempt.json').read_text())
 if a!=q['attempt']:raise ValueError('Attempt changed before evidence staging')
 validate_binding(a,q['evidence'],q['env']);validate(root,q['evidence'],q['env']['EXPECTED_TPU'],time.time())
 if pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()!=q['evidence']['boot_id']:raise ValueError('Worker rebooted')
 if (root/('dispatched-'+a['run_id']+'-restore'+str(a['restore_step'])+'.json')).exists():raise ValueError('Existing smoke attempt must be inspected')
 atomic(root/'launch-prerequisites.json',q['evidence'])
print(json.dumps({'run_id':a['run_id'],'state':'FRESH_PREREQUISITES_STAGED_NOT_DISPATCHED'}))
"""
    staged=json.loads(t.ssh('python3 -c '+shlex.quote(staging),input=json.dumps(q),timeout=60))
    if staged.get('run_id')!=args.run_id:raise ValueError('Evidence staging result differs')
    print(json.dumps(dict(staged,verified_at=evidence['verified_at'])))
if __name__=='__main__':main()
