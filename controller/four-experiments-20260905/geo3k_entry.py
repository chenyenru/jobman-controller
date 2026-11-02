"""Run Geo3K with a synchronous region-local durable checkpoint hook."""
import json
import os
from pathlib import Path
import subprocess
import sys
import jax
from jax.experimental import multihost_utils
from qwen3vl.grpo import tracking

save=tracking.save_full_state

def save_and_publish(manager,**kwargs):
    # This archive publisher was validated on a single host. A distributed
    # Orbax save to separate local disks is not one complete checkpoint on
    # process 0, so it must not be advertised as durable multi-host recovery.
    if jax.process_count()!=1:
        raise RuntimeError('Local checkpoint archive publication supports one host only; multi-host GRPO requires a separately validated same-region shared checkpoint destination.')
    save(manager,**kwargs)
    step=kwargs['step']
    if jax.process_index()==0:
        result=subprocess.run([sys.executable,str(Path(__file__).with_name('checkpoint_archive.py')),
            'publish','--directory',str(manager.directory),'--step',str(step),
            '--bucket',os.environ['CHECKPOINT_BUCKET'],'--prefix',os.environ['CHECKPOINT_PREFIX']],
            text=True,capture_output=True,check=True)
        line=[line for line in result.stdout.splitlines() if line.startswith('DURABLE_CHECKPOINT=')][-1]
        receipt=json.loads(line.split('=',1)[1])
        path=Path(manager.directory).parent/'latest-durable-checkpoint.json'
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(receipt,sort_keys=True));tmp.replace(path)
        print(line,flush=True)
    multihost_utils.sync_global_devices(f'durable-checkpoint-{step}')

tracking.save_full_state=save_and_publish
from qwen3vl.grpo.__main__ import main
main()
