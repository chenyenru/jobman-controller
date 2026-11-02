"""Staged KV candidate: preserve prefill tracing and optimize single-token writes.

Not installed in the live trainer. FAST_PATH retains the existing opt-in ABI so
an unchanged full-length output-parity gate can evaluate this candidate later.
"""
import jax
import jax.numpy as jnp

FAST_PATH = False


def update_kv_cache(cache, update, end_index):
    def ragged(args):
        c, u, e = args
        return jax.vmap(lambda row, value, index: jax.lax.dynamic_update_slice(
            row, value, (index, 0, 0)))(c, u, e)

    # Width is a static input shape. Prefill follows exactly the original JAX
    # operations whether the opt-in flag is enabled or disabled.
    if not FAST_PATH or update.shape[1] != 1:
        return ragged((cache, update, end_index))

    def aligned(args):
        c, u, e = args
        return jax.lax.dynamic_update_slice(c, u, (0, e[0], 0, 0))

    return jax.lax.cond(jnp.all(end_index == end_index[0]), aligned, ragged,
                        (cache, update, end_index))
