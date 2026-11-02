"""Recover bookkeeping races only after authoritative terminal-claim evidence."""
ACTIVE={'RUNNING','UNKNOWN','LAUNCHING'}

def stale_loss_block(continuation,rows):
    if continuation.get('phase')!='blocked':return False
    if continuation.get('reason')!='external claim was completed or superseded':return False
    if not rows or any(r['state'] in ACTIVE for r in rows):return False
    return rows[-1]['state']=='LOST'

def observe_absence(store,claim,detail):
    current=next((r for r in store.rows() if r['run_id']==claim['run_id']),None)
    if current is None:raise ValueError('Unknown external run')
    if current['state'] in {'LOST','SUCCEEDED'}:return current
    try:return store.observe(claim['claim_token'],'ABSENT',detail=detail)
    except ValueError as exc:
        if str(exc)!='external claim was completed or superseded':raise
        current=next((r for r in store.rows() if r['run_id']==claim['run_id']),None)
        if current and current['state'] in {'LOST','SUCCEEDED'}:return current
        raise
