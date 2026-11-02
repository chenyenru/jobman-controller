"""Synchronous periodic full-state publication; no production launch authority.

Keep fine-grained saves worker-local. Publish every ten updates and the final
update: immutable objects once per checkpoint, at most nine intervening updates
without a new durable checkpoint. Launch configuration must opt into synchronous
checkpointing and pass the exact-topology smoke before using this callback.
"""
from checkpoint_lifecycle import publish_closed_checkpoint

def due(step,total=233,interval=10):
    if any(type(v) is not int or v<1 for v in (step,total,interval)) or step>total:
        raise ValueError('Invalid production checkpoint schedule')
    return step==total or step%interval==0

def save_and_publish(trainer,checkpoint_dir,recipe_hash,data_hash,*,root,run_id,publisher=publish_closed_checkpoint):
    step=trainer.train_steps
    if not due(step):return None
    manager=trainer.checkpoint_manager
    options=getattr(manager,'_options',None)
    if options is None or getattr(options,'enable_async_checkpointing',None) is not False:
        raise ValueError('Periodic publication requires the validated synchronous checkpoint API')
    metadata=trainer.custom_checkpoint_metadata()
    required=dict(checkpoint_kind='full-model-and-optimizer',recipe_hash=recipe_hash,data_hash=data_hash,optimizer_steps=step,consumed_microbatches=4*step)
    if any(metadata.get(k)!=v for k,v in required.items()) or trainer.optimizer is None:
        raise ValueError('Full-state optimizer/data metadata differs')
    saved=manager.save(step,trainer.model,trainer.optimizer,force=True,custom_metadata=metadata)
    if saved is not True or manager.latest_step()!=step:
        raise ValueError('Synchronous checkpoint completion not verified')
    return publisher(checkpoint_dir,step,recipe_hash,data_hash,root=root,run_id=run_id)


def install_periodic_hook(hooks_class,checkpoint_dir,recipe_hash,data_hash,*,root,run_id,process_count,process_index,publisher=publish_closed_checkpoint):
    """Attach publication to completed updates on the authorized single host.

    This is explicitly installed by a future validated production entrypoint;
    importing this module does not change hooks or enable production.
    """
    if process_count != 1 or process_index != 0:
        raise ValueError('Periodic SFT hook requires the validated single-host topology')
    if getattr(hooks_class,'_cot_periodic_checkpoint_installed',False):
        raise ValueError('Periodic checkpoint hook already installed')
    original=hooks_class.on_train_step_end
    last_completed=None
    def on_end(self,ctx,train_step,train_loss,step_time=0.0):
        nonlocal last_completed
        completed=ctx.train_steps
        if (type(completed) is not int or type(train_step) is not int
                or completed != train_step+1 or not 1 <= completed <= 233
                or (last_completed is not None and completed != last_completed+1)):
            raise ValueError('Periodic hook must receive each completed optimizer update exactly once')
        result=original(self,ctx,train_step,train_loss,step_time)
        save_and_publish(ctx,checkpoint_dir,recipe_hash,data_hash,root=root,
                         run_id=run_id,publisher=publisher)
        last_completed=completed
        return result
    hooks_class.on_train_step_end=on_end
    hooks_class._cot_periodic_checkpoint_installed=True
    return on_end
