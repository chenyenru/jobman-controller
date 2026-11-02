"""Reserve exact training targets while their local staging supervisor is alive."""
import json,subprocess
from pathlib import Path

def reservations():
    root=Path('/home/rebecca/controller/central-recovery-20260920')
    config=json.loads((root/'config.json').read_text())
    out={}
    for kind,spec in config['workloads'].items():
        if kind=='qwen3vl':
            path=Path(spec['root'])/'capacity-continuation.json'
            unit='geo3k-parity-20260919-idle-continuation.service'
            phases={'staging','restoring','launched'}
        elif kind.startswith('gemma_grpo'):
            path=Path(spec['root'])/'controller-state.json'
            unit=spec['recovery_unit'];phases={'STAGING_DEPLOYMENT','STAGING_RUNTIME','INITIALIZING','TRAINING'}
        else:continue
        try:s=json.loads(path.read_text())
        except FileNotFoundError:continue
        if s.get('phase') not in phases:continue
        if subprocess.run(['systemctl','--user','is-active','--quiet',unit],capture_output=True).returncode:continue
        name=s.get('tpu') or (s.get('attempt') or {}).get('node',{}).get('name') or s.get('target')
        if name:out[name.split('/')[-1]]=spec['experiment_id']
    for r in config.get('capacity_reservations',[]):
        if subprocess.run(['systemctl','--user','is-active','--quiet',r['unit']],capture_output=True).returncode==0:
            if r.get('tpu'):out[r['tpu']]=r['experiment_id']
            # A resource_id reservation follows Jobman's spot replacements, which get new TPU names.
            if r.get('resource_id'):
                try:
                    from jobman.database import Database
                    identity=Database().resource_observation_identity(r['resource_id'])
                except ImportError:identity=None
                if identity and identity.get('tpu_name'):out[identity['tpu_name']]=r['experiment_id']
    return out
