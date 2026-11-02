"""Confirmed cloud preemptions are capacity losses, not recovery failures."""
import json

def preempted(evidence):
    if isinstance(evidence,str):
        try:evidence=json.loads(evidence)
        except (ValueError,TypeError):return False
    if not isinstance(evidence,dict):return False
    if evidence.get('vm_state')=='PREEMPTED' or evidence.get('state')=='PREEMPTED':return True
    return any(preempted(evidence.get(k)) for k in ('detail','capacity_recovery','preemption_evidence'))

def count_loss(state,key,evidence):
    if key in state.setdefault('counted_failures',[]):return
    state['counted_failures'].append(key)
    if preempted(evidence):state.setdefault('excluded_preemptions',[]).append(key)
    else:state['failures_without_progress']=state.get('failures_without_progress',0)+1
