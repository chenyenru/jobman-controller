#!/usr/bin/env python3
"""Release the exact tracked smoke only after all workers finish preparation."""
from concurrent.futures import ThreadPoolExecutor
import json
import shlex
import subprocess
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
from launch_gemma_east5 import RUN, launcher
from stop_exact_gemma_sft import direct_context

def main():
    receipt = json.loads(launcher.RECEIPT.read_text())
    rows = [r for r in ExternalRuns(Database()).rows(RUN["experiment"])
            if r["state"] in launcher.ACTIVE]
    assert len(rows) == 1 and rows[0]["run_id"] == receipt["run_id"]
    context = direct_context(Database(), RUN)
    job = RUN["job_id"]
    root = str(launcher.ROOT)
    def check(i):
        code = f'''import json,os
from pathlib import Path
p=Path({root!r})
s=json.loads((p / {f'{job}.worker-{i}.status.json'!r}).read_text())
assert s['run_id']=={receipt['run_id']!r} and s['worker']=={i}
assert s['state']=='RUNNING', s
os.kill(s['wrapper_pid'],0); os.kill(s['child_pid'],0)
assert (p / {f'{job}.worker-{i}.runtime-ready'!r}).is_file(), 'runtime not ready'
assert 'RUNTIME_READY_WAITING_FOR_ALL_WORKERS' in (p / {f'{job}.worker-{i}.log'!r}).read_text()
print('READY', {i})'''
        r=subprocess.run([*context[i], 'python3 -c '+shlex.quote(code)], capture_output=True,text=True,timeout=45)
        if r.returncode: raise RuntimeError(f'Worker {i}: '+r.stderr[-1000:])
        return r.stdout.strip()
    with ThreadPoolExecutor(max_workers=8) as pool:
        print(list(pool.map(check,range(8))),flush=True)
    # The marker is private to this job and cannot release a different attempt.
    def release(i):
        subprocess.run([*context[i], 'touch '+shlex.quote(f'{root}/{job}.release')],check=True,timeout=45)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(release,range(8)))
    print('ALL_WORKERS_RELEASED',flush=True)

if __name__ == '__main__': main()
