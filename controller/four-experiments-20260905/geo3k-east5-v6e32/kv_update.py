"""Equivalent KV update with a contiguous fast path for aligned row cursors."""
import jax
import jax.numpy as jnp


FAST_PATH=False

def update_kv_cache(cache,update,end_index):
    def ragged(args):
        c,u,e=args
        return jax.vmap(lambda row,value,index:jax.lax.dynamic_update_slice(row,value,(index,0,0)))(c,u,e)
    def aligned(args):
        c,u,e=args
        return jax.lax.dynamic_update_slice(c,u,(0,e[0],0,0))
    if not FAST_PATH:
        return ragged((cache,update,end_index))
    return jax.lax.cond(jnp.all(end_index==end_index[0]),aligned,ragged,(cache,update,end_index))
