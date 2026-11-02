"""Full eight-host GRPO with synchronous regional-GCS or private-HF durability."""
import json
import os
from pathlib import Path
import subprocess
import sys

import jax
import numpy as np
from jax.experimental import multihost_utils
from qwen3vl.grpo import tracking

save=tracking.save_full_state
restore=tracking.restore_full_state
restored=False
profiler_server=None


def storage_guard(directory):
    from checkpoint_archive import region
    transport = os.environ.get('GEO3K_CHECKPOINT_TRANSPORT','gcs')
    here = region()
    expected = os.environ.get('GEO3K_EXPECTED_ZONE','us-east5-b').rsplit('-',1)[0]
    if here != expected: raise RuntimeError('Training compute identity changed')
    if transport not in {'gcs','huggingface'}: raise RuntimeError('Unknown checkpoint transport')
    if transport=='gcs' and here!='us-east5': raise RuntimeError('cross-region checkpoint access refused')
    expected = (1,8,8) if os.environ.get('GEO3K_TOPOLOGY')=='v6e-8' else (8,4,32)
    if (jax.process_count(),jax.local_device_count(),jax.device_count()) != expected:
        raise RuntimeError('unexpected distributed topology')
    root=Path(directory).resolve()
    shared=Path(os.environ['GEO3K_SHARED'])
    if not root.is_relative_to(shared): raise RuntimeError('checkpoint escaped shared filesystem')
    kind=subprocess.check_output(['findmnt','-T',str(shared),'-n','-o','FSTYPE'],text=True).strip()
    if int(os.environ['JAX_PROCESS_ID'])==0:
        if kind not in {'ext4','xfs','btrfs'}: raise RuntimeError('checkpoint server must use local disk')
    else:
        source=subprocess.check_output(['findmnt','-T',str(shared),'-n','-o','SOURCE'],text=True).strip()
        if kind!='nfs4' or source!=os.environ['GEO3K_NFS_SOURCE']:
            raise RuntimeError('unverified shared checkpoint source')


def save_and_publish(manager,**kwargs):
    storage_guard(manager.directory)
    save(manager,**kwargs)
    step=kwargs['step']
    multihost_utils.sync_global_devices(f'full-state-committed-{step}')
    error=0
    primary=int(os.environ['JAX_PROCESS_ID'])==0
    if primary:
        try:
            hf = os.environ.get('GEO3K_CHECKPOINT_TRANSPORT','gcs')=='huggingface'
            script = 'hf_checkpoint_archive.py' if hf else 'checkpoint_archive.py'
            storage_args = [] if hf else ['--bucket','rebecca_east5','--prefix',os.environ['CHECKPOINT_PREFIX']]
            result=subprocess.run([sys.executable,str(Path(__file__).with_name(script)),
                'publish','--directory',str(manager.directory),'--step',str(step),*storage_args],
                text=True,capture_output=True,check=True)
            line=next(line for line in result.stdout.splitlines() if line.startswith('DURABLE_CHECKPOINT='))
            receipt=json.loads(line.split('=',1)[1])
            print(line,flush=True)
            path=Path(os.environ['GEO3K_SHARED'])/'latest-durable-checkpoint.json'
            temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(receipt));temporary.replace(path)
        except Exception as exc:
            error=1
            print('DURABLE_CHECKPOINT_FAILED '+str(exc),flush=True)
    failed=multihost_utils.broadcast_one_to_all(np.asarray(error,dtype=np.int32),is_source=primary)
    if int(failed): raise RuntimeError('durable checkpoint publication failed; see process 0')


def restore_checked(*args,**kwargs):
    global restored, profiler_server
    storage_guard(args[0])
    result=restore(*args,**kwargs)
    if os.environ.get('GEO3K_RECOVERY_STEP') and result!=(int(os.environ['GEO3K_RECOVERY_STEP']),int(os.environ['GEO3K_RECOVERY_ROLLOUT_STEP'])):
        raise RuntimeError('Recovered optimizer/rollout counters differ from durable production receipt')
    if os.environ.get('GEO3K_PHASE')=='restore-validation' and result!=(1,1):
        raise RuntimeError('restored optimizer/rollout counters differ from validation checkpoint')
    restored=True
    if os.environ.get('GEO3K_BENCHMARK_COMPLETION_MICRO2') == '1':
        from completion_microbatch_probe import install as install_micro2
        install_micro2()
    if os.environ.get('GEO3K_BENCHMARK_GROUPED') == '1':
        from grouped_tuning import install
        install()
    if os.environ.get('GEO3K_BENCHMARK_KV') == '1':
        from kv_tuning import install
        install()
    if os.environ.get('GEO3K_BENCHMARK_BATCHING') == '1':
        from rollout_tuning import install
        install()
    if os.environ.get('GEO3K_XPROF_PORT'):
        port=int(os.environ['GEO3K_XPROF_PORT'])
        if os.environ.get('GEO3K_TOPOLOGY') not in {'v6e-8','v6e-32'} or port != 9999:
            raise RuntimeError('Unapproved profiler topology/port')
        profiler_server=jax.profiler.start_server(port)
        print(f'GEO3K_XPROF_READY port={port}',flush=True)
    return result


tracking.save_full_state=save_and_publish
tracking.restore_full_state=restore_checked
from qwen3vl.grpo.__main__ import main
main()
if os.environ.get('GEO3K_RECOVERY_STEP') and not restored:
    raise RuntimeError('Recovery never restored full model and optimizer state')
if os.environ.get('GEO3K_PHASE')=='restore-validation':
    if not restored: raise RuntimeError('restore validation never restored the full state')
    multihost_utils.sync_global_devices('all-hosts-full-state-restore-validated')
    print('GEO3K_ALL_HOSTS_FULL_STATE_RESTORE_VALIDATED',flush=True)
else:
    print('GEO3K_PHASE_COMPLETE='+os.environ['GEO3K_PHASE'],flush=True)
