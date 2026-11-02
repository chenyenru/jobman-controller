"""Checkpoint cadence and local handoff validation, independent of JAX."""
from pathlib import Path

def checkpoint_due(step,total=1000,interval=4):
 if step<=0 or interval<=0:raise ValueError('Positive step and interval required')
 return step%interval==0 or step==total

def local_state_usable(state,root,run_id):
 if state.get('run_id')!=run_id:return False
 base=(Path(root)/'handoff'/run_id).resolve()
 for key in ['weights','training']:
  path=Path(state.get(key,''))
  if not path.is_absolute() or not path.resolve().is_relative_to(base):return False
  if not (path/'_METADATA').is_file():return False
 return True

def next_durable_step(step,interval=4):
 return (step//interval+1)*interval
