"""Release completed rollout KV buffers before colocated actor backward."""
import functools

def wrap(generate,sync,barrier):
    def rpc(engine,method):
        sampler=engine.rollout._sampler
        llm=sampler.llm if sampler.llm is not None else sampler._driver.llm_engine
        llm.collective_rpc(method)
    @functools.wraps(generate)
    def generated(self,*args,**kwargs):
        if getattr(self,'_gemma_kv_released',False):
            rpc(self,'reinitialize_kv_cache');self._gemma_kv_released=False
        result=generate(self,*args,**kwargs)
        barrier()
        rpc(self,'delete_kv_cache');self._gemma_kv_released=True
        print('GEMMA_ROLLOUT_KV_RELEASED_BEFORE_ACTOR',flush=True)
        return result
    @functools.wraps(sync)
    def synced(self,*args,**kwargs):
        result=sync(self,*args,**kwargs)
        # Tunix update_params always reinitializes the cache after weight sync.
        self._gemma_kv_released=False
        return result
    return generated,synced

def install():
    import jax
    from tunix.rl import rl_cluster
    cls=rl_cluster.RLEngine
    cls.generate,cls.sync_weights=wrap(cls.generate,cls.sync_weights,jax.effects_barrier)
