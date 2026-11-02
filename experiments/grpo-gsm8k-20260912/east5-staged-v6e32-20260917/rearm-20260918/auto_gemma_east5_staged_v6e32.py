"""Explicit additional v6e32 staged smoke on the user-selected generation."""
from pathlib import Path
import shlex,time,json
import auto_gemma_v6e32_smoke as launch

def validate_replacement(identity):
    if (identity.get('project')!='vision-mix' or identity.get('zone')!='us-east5-b'
            or identity.get('accelerator')!='v6e-32'
            or identity.get('queue_name')!='us-east5-v6e32-five-20260914'
            or identity.get('config_hash')!='384dcf6ad6df5ab10f057ea6ddf85ad5ba4cf533a04c32afa2bfbbe44736dc1b'
            or not isinstance(identity.get('generation'),int) or identity['generation']<4
            or not identity.get('tpu_name','').startswith('rebecca-jobman-us-east5-v6e32-five-2026-')):
        raise RuntimeError('Replacement is outside the authorized slot/configuration')


def configure():
    launch.REGION='us-east5';launch.BUCKET='rebecca_east5'
    rid='us-east5-v6e32-five-20260914:1'
    identity=launch.Database().resource_observation_identity(rid)
    validate_replacement(identity)
    launch.EXACT_TARGET=(rid,identity['tpu_name'])
    launch.EXPERIMENT='gemma4-base-grpo-v6e32-staged-east5-20260917'
    launch.JOB=launch.EXPERIMENT+'-r1'
    launch.STATE_DIR=Path('/home/rebecca/.local/state/gemma-v6e32-staged-east5-20260917')
    launch.STATE=launch.STATE_DIR/'status.json'
    launch.OUTPUT='gs://rebecca_east5/afterpretraining/grpo-gsm8k/smoke/'+launch.JOB
    launch.CHECKPOINT='gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/_CHECKPOINT_METADATA'
    launch.MANIFEST=launch.ROOT/'east5-staged-v6e32-20260917/launch-manifest.json'
    original=launch.worker_command
    def staged_command(state,worker):
        return original(state,worker).replace('nohup env ','nohup env GEMMA_STAGED_SMOKE=1 ',1)
    launch.worker_command=staged_command
    original_stage=launch.stage_worker
    def stage_worker(node,aliases,worker,files):
        launch.remote(node,aliases,worker,'umask 077; touch /home/rebecca/.netrc')
        original_stage(node,aliases,worker,files)
        merge="""import netrc,os,pathlib
p=pathlib.Path('/home/rebecca/.netrc')
s=pathlib.Path('/home/rebecca/grpo-gsm8k-20260912/.staged-wandb.netrc')
old=netrc.netrc(str(p));new=netrc.netrc(str(s))
assert set(new.hosts)=={'api.wandb.ai'}
old.hosts['api.wandb.ai']=new.hosts['api.wandb.ai']
tmp=p.with_name('.netrc.staged-tmp');tmp.write_text(str(old));tmp.chmod(0o600);os.replace(tmp,p);s.unlink()
"""
        launch.remote(node,aliases,worker,'python3 -c '+shlex.quote(merge))
    launch.stage_worker=stage_worker

if __name__=='__main__':
    configure()
    deadline=launch.STATE_DIR/'availability-deadline.json'
    if time.time()>json.loads(deadline.read_text())['until']:
        launch.save(launch.read_state(),'WAITING_FOR_CAPACITY',reason='Bounded availability window expired; run remains pending; no further cloud probes')
    else:launch.main()
