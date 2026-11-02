"""Durable attempt budgets scoped to immutable Cloud TPU instance IDs.

Counting is always durable; blocking is opt-in. LIMIT is None by default, so a
recorded failure never by itself stops a training or inference run from being
retried. Set JOBMAN_RETRY_LIMIT to restore a cap.
"""
import os

_cap = os.environ.get("JOBMAN_RETRY_LIMIT", "").strip()
LIMIT = int(_cap) if _cap else None

def identity(node):
    value=node.get('id')
    if value is None or str(value)=='':raise ValueError('Immutable TPU instance ID required for retry accounting')
    return str(value)

def select(state,node,key='failures_without_progress'):
    current=identity(node)
    budgets=state.setdefault('instance_retry_budgets',{})
    field='retry_instance_id_'+key
    previous=state.get(field)
    if previous is not None:
        budgets.setdefault(key,{})[previous]=int(state.get(key,0))
    values=budgets.setdefault(key,{})
    # Existing counts stay attached to the first observed instance during migration.
    if previous is None:values.setdefault(current,int(state.get(key,0)))
    state[field]=current
    state[key]=values.get(current,0)
    return state[key]

def permitted(state,node,key='failures_without_progress'):
    count=select(state,node,key)
    return LIMIT is None or count<LIMIT
