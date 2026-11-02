"""Public HF recovery every four steps; regional bucket backup every eighty."""
from pathlib import Path

def due(step,interval,total=1000):
 if step<=0 or interval<=0:raise ValueError('Positive step and interval required')
 return step%interval==0 or step==total

def local_usable(state,root,run_id):
 if state.get('run_id')!=run_id:return False
 base=(Path(root)/'local-checkpoints'/run_id).resolve()
 return all(Path(state.get(k,'')).is_absolute() and Path(state[k]).resolve().is_relative_to(base) and (Path(state[k])/'_METADATA').is_file() for k in ['weights','training'])

def retired_versions(steps,keep=3,pinned=()):
 ordered=sorted(set(steps));protected=set(ordered[-keep:])|set(pinned)
 return [s for s in ordered if s not in protected]

def safe_member(name):
 p=Path(name)
 return bool(p.parts) and not p.is_absolute() and '..' not in p.parts and p.parts[0] in {'weights','training','COMMITTED.json','protocol.json','manifest.json','README.md'}
