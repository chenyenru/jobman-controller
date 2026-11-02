"""Bounded Geo3K comparison adapter using supported trainer/Jobman hooks."""
from pathlib import Path
import json,os,hashlib,types,time
import jax
import numpy as np
from jax.experimental import multihost_utils
from qwen3vl.grpo import data,tracking
R=Path(os.environ['QWEN_PARITY_ROOT']);P=json.loads((R/'protocol.json').read_text())
order=json.loads((R/'train-order.json').read_text())
assert hashlib.sha256((R/'train-order.json').read_bytes()).hexdigest()==P['train_order_sha256']
original_dataset=data.create_dataset

def create_dataset(config):
    if config.dataset_task!='geo3k':return original_dataset(config)
    assert jax.process_count()==8 and config.num_prompts==64 and config.train_micro_batch_size==128
    ds=data._load_hf_dataset(config.dataset_id,'train');assert len(ds)==2101
    host=jax.process_index()
    for batch in range(20):
        for local in range(64):
            position=batch*512+(local//16)*128+host*16+local%16
            idx=order[position]
            row=dict(ds[idx]);row.update(source_index=idx,epoch=position//2101,sample_weight=1.0)
            yield data.PrepareGeo3K().map(row)
data.create_dataset=create_dataset

original_manifest=data.dataset_sampling_manifest
def sampling_manifest(config,*,process_count):
    result=original_manifest(config,process_count=process_count)
    result.update(prompt_dataset_sampling='fixed-parity-order-with-contiguous-optimizer-minibatches-v1',prompt_dataset_shuffle=True,prompt_dataset_shuffle_seed=0,prompt_dataset_target_real_samples=10240,prompt_dataset_target_rollouts=20,prompt_dataset_target_padding_samples=0,prompt_dataset_target_train_epochs=10240/2101,parity_train_order_sha256=P['train_order_sha256'])
    return result
data.dataset_sampling_manifest=sampling_manifest

original_init=tracking.initialize_wandb

def init(*args,**kwargs):
    extra=kwargs.setdefault('extra_config',{});extra['parity_protocol']=P
    extra['manifest_sha256']=hashlib.sha256((R/'protocol.json').read_bytes()).hexdigest()
    return original_init(*args,**kwargs)
tracking.initialize_wandb=init
save=tracking.save_full_state

def save_publish(manager,**kwargs):
    save(manager,**kwargs)
    step=kwargs['step'];primary=int(os.environ['JAX_PROCESS_ID'])==0
    multihost_utils.sync_global_devices(f'parity-saved-{step}')
    error=0
    if primary:
        try:
            from google.cloud import storage
            import checkpoint_archive
            args=types.SimpleNamespace(directory=Path(str(manager.directory)),step=step,bucket=P['recovery']['bucket'],prefix=P['experiment_id'])
            receipt=checkpoint_archive.publish(args,storage.Client())
            receipt['published_at']=time.time();receipt['restore_verified']=False
            latest=R/'shared/latest-durable.json';tmp=latest.with_suffix('.tmp');tmp.write_text(json.dumps(receipt));tmp.replace(latest)
            print('DURABLE_CHECKPOINT='+json.dumps(receipt),flush=True)
        except Exception as exc:
            error=1;print('DURABLE_CHECKPOINT_FAILED '+str(exc),flush=True)
    if int(multihost_utils.broadcast_one_to_all(np.asarray(error),is_source=primary)):
        raise RuntimeError('Regional durable snapshot failed')
tracking.save_full_state=save_publish
from qwen3vl.grpo.runner import main
main()
print('PARITY_TRAINING_COMPLETE',flush=True)
