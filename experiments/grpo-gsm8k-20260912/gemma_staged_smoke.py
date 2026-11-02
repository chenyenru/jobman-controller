"""Staged diagnostic: short kernels, cached real batch, full update."""
import dataclasses,functools,hashlib,json,os
from pathlib import Path
import numpy as np
import gemma_update_capture as capture


def canonical(value):
    if isinstance(value,dict):return {k:canonical(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [canonical(v) for v in value]
    if hasattr(value,'tolist'):return value.tolist()
    return value


def batch_key(identity,micro_batches,micro_batch_sizes):
    return hashlib.sha256(json.dumps(canonical(dict(identity=identity,inputs=micro_batches,sizes=micro_batch_sizes)),sort_keys=True).encode()).hexdigest()


def reusable_identity(audit):
    identity=capture.context(audit)
    # The host optimizer consumes prepared examples; it does not produce them.
    identity.pop('host_adapter_sha256',None)
    config=json.loads((Path(audit)/'resolved-trainer.json').read_text())
    # Only run labels/output locations differ between identical step-zero retries.
    for key in ('run_name','wandb_run_name','base_output_directory','checkpoint_dir','tensorboard_dir','metrics_dir'):
        config.pop(key,None)
    identity['config_sha256']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    return identity



def legacy_prepared_chunk(cache_root, identity, micro_batches, micro_batch_sizes):
    """Read old chunks across host-backward fixes, keeping all data guards."""
    for manifest in sorted(Path(cache_root).glob('*/chunk-0000.json')):
        saved=json.loads(manifest.read_text())['identity']
        if 'host_adapter_sha256' not in saved:continue
        normalized={k:v for k,v in saved.items() if k!='host_adapter_sha256'}
        if normalized!=identity:continue
        # The legacy directory binds the original prompts and microbatch sizes.
        if manifest.parent.name!=batch_key(saved,micro_batches,micro_batch_sizes):continue
        return manifest.parent,saved
    return None


def validate_collective_cache(keys,flags):
    keys=np.asarray(keys).reshape(-1,32);flags=np.asarray(flags).reshape(-1)
    if len(keys)!=8 or len(flags)!=8 or not np.all(keys==keys[0]):
        raise ValueError('Multihost saved-batch identity differs across workers')
    if not (np.all(flags==0) or np.all(flags==1)):
        raise ValueError('Incomplete multihost cache: preserve artifacts; no worker may skip collectives')


def install(rl_cluster,rl_learner,audit,root):
    if os.environ.get('GEMMA_V6E8_SMOKE')!='1' and os.environ.get('GEMMA_V6E32_SMOKE')!='1':raise ValueError('Staged smoke requires v6e8 or v6e32')
    import jax
    from tunix.rl.grpo.grpo_learner import TrainExample
    audit=Path(audit);cache_root=Path(root)/'step-zero-update-cache'
    original=rl_learner.RLLearner._process_accumulated_batches
    probed=set()
    def phase(name,**data):
        record=dict(phase=name,**data)
        with (audit/'stages.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        print('GEMMA_STAGED_SMOKE '+json.dumps(record),flush=True)
    @functools.wraps(original)
    def prepare(self,micro_batches,micro_batch_sizes,mode):
        if not micro_batches or getattr(mode,'name',None)!='TRAIN':
            return original(self,micro_batches,micro_batch_sizes,mode)
        expected=8 if os.environ.get('GEMMA_V6E32_SMOKE')=='1' else 1
        if jax.process_count()!=expected:raise ValueError('Staged smoke process count mismatch')
        engine=self.rl_engine
        with jax.transfer_guard('allow'):
            if int(engine.actor_trainer.optimizer.step[...])!=0:raise ValueError('Replay requires step zero')
        if engine not in probed:
            phase('actor_reload_probe_started')
            with engine._get_mesh_and_logical_axis_rules_cm(rl_cluster.Role.ACTOR):
                engine._maybe_load_model_from_cpu(engine.actor_trainer.model,rl_cluster.Role.ACTOR)
                engine._maybe_offload_model_to_cpu(engine.actor_trainer.model,rl_cluster.Role.ACTOR)
            phase('actor_reload_probe_passed')
            prompts=[p for b in micro_batches for p in b['prompts']]
            prompts=(prompts*16)[:16]
            phase('short_kernel_probe_started',prompts=16,max_new_tokens=8)
            engine.generate(prompts,mode=mode,micro_batch_size=16,max_generation_steps=8)
            phase('short_kernel_probe_passed')
            probed.add(engine)
        identity=reusable_identity(audit)
        identity['required_microbatches']=len(micro_batch_sizes)
        key=batch_key(identity,micro_batches,micro_batch_sizes);target=cache_root/key
        present=(target/'chunk-0000.json').exists()
        load_identity=identity
        if not present and expected==1:
            legacy=legacy_prepared_chunk(cache_root,identity,micro_batches,micro_batch_sizes)
            if legacy is not None:
                target,load_identity=legacy;present=True
        if expected>1:
            from jax.experimental import multihost_utils
            keys=np.asarray(multihost_utils.process_allgather(np.frombuffer(bytes.fromhex(key),dtype=np.uint8),tiled=False))
            flags=np.asarray(multihost_utils.process_allgather(np.array(present,dtype=np.int32))).reshape(-1)
            validate_collective_cache(keys,flags)
        if present:
            error=None;result=None
            try:result=capture.load_complete(target,load_identity,TrainExample)
            except Exception as exc:error=exc
            if expected>1:
                okay=np.asarray(multihost_utils.process_allgather(np.array(error is None,dtype=np.int32))).reshape(-1)
                if not np.all(okay):raise ValueError('At least one worker has an invalid saved batch') from error
                content=hashlib.sha256(json.dumps(canonical([dataclasses.asdict(ex) for ex in result]),sort_keys=True).encode()).digest()
                hashes=np.asarray(multihost_utils.process_allgather(np.frombuffer(content,dtype=np.uint8),tiled=False)).reshape(-1,32)
                if not np.all(hashes==hashes[0]):raise ValueError('Saved batch contents differ across workers')
            elif error is not None:raise error
            phase('prepared_batch_reused',path=str(target),microbatches=len(result))
            return result
        phase('prepare_training_batch_started',microbatches=len(micro_batch_sizes))
        result=original(self,micro_batches,micro_batch_sizes,mode)
        if len(result)!=len(micro_batch_sizes):raise ValueError('Unexpected prepared batch count')
        capture.save_chunk(target,result,identity)
        phase('prepared_batch_saved',path=str(target),microbatches=len(result))
        return result
    rl_learner.RLLearner._process_accumulated_batches=prepare
    update=rl_cluster.RLEngine.update_actor
    @functools.wraps(update)
    def measured(self,*args,**kwargs):
        n=self.actor_trainer.iter_steps
        phase('backward_microbatch_started',microbatch=n+1)
        result=update(self,*args,**kwargs)
        with jax.transfer_guard('allow'):step=int(self.actor_trainer.optimizer.step[...])
        phase('backward_microbatch_complete',microbatch=self.actor_trainer.iter_steps,optimizer_step=step)
        return result
    rl_cluster.RLEngine.update_actor=measured
