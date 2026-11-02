"""Use one of two authorized east5 v5p slots; never hold a spare placement."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parent
STATE_DIR=Path('/home/rebecca/.local/state/gemma-v6e32-smoke-auto')
STATE=STATE_DIR/'status.json'
RECIPES={f'v5p-{n}':ROOT/f'v5p{n}-auto-20260917'/'recovery.py' for n in (64,32)}
TERMINAL={'NEEDS_ATTENTION','REVIEW_REQUIRED'}

def order(state):
    if state.get('phase') in TERMINAL:return []
    if state.get('run_id'):
        accelerator=state.get('identity',{}).get('accelerator')
        if accelerator not in RECIPES:raise ValueError('Existing placement has another recipe; preserve it for review')
        return [accelerator]
    return list(RECIPES)

def read():return json.loads(STATE.read_text()) if STATE.exists() else {}

def main():
    STATE_DIR.mkdir(parents=True,exist_ok=True)
    with (STATE_DIR/'v5p-selection.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        attempts=[]
        for accelerator in order(read()):
            subprocess.run([sys.executable,str(RECIPES[accelerator])],check=True,timeout=2100)
            state=read();attempts.append(dict(accelerator=accelerator,phase=state.get('phase'),reason=state.get('reason'),candidate_errors=state.get('candidate_errors',[]),checked_at=time.time()))
            path=STATE_DIR/'v5p-selection.json';tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(policy='one active logical smoke; prefer v5p64, then v5p32; no standby claim',attempts=attempts),indent=2)+'\n');tmp.replace(path)
            if state.get('run_id') or state.get('phase') in TERMINAL:break

if __name__=='__main__':main()
