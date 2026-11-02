"""Correct multi-host placement of host-replicated RL batches (2026-10-02).

tunix.sft.sharding_utils.shard_input builds the global array with
jax.make_array_from_process_local_data(sharding, x) and no global_shape, so JAX treats each
host's full copy of the rollout batch as that host's *local slice* and assembles a global array
with process_count times too many rows; rl_cluster then slices [0:batch] of it. On meshes where a
host's batch shards are not the leading ones (v5p-64 FSDP16xTP2: even hosts hold shards 0-15, odd
hosts 16-31), rows 64-127 of the scored batch are another host's rows 0-63. Reference and old
logprobs were therefore those of completions 0-63 stored against completions 64-127: KL ~10 at
step 1, per-token "garbage" starting exactly at completion i's length (its pad tokens).
Verified on 2026-10-01/02: ref logps of microbatch 1 byte-identical to microbatch 0, 96/96 rows.

Every RL call site passes a host-replicated full batch (verified byte-identical across hosts), so
the correct placement is jax.device_put(x, sharding): each host supplies its addressable shards
from the full array. Already-sharded or non-addressable inputs keep tunix's behaviour.
"""
import jax
import numpy as np


def install():
    from tunix.sft import sharding_utils
    from jax.interpreters import pxla
    import jax.sharding as shd
    original = sharding_utils.shard_input

    def shard_input(input_data, data_sharding_axis):
        mesh = pxla.thread_resources.env.physical_mesh
        if mesh.empty:
            return input_data
        pspec = shd.PartitionSpec(*data_sharding_axis)

        def place(x):
            if isinstance(x, jax.Array) and not x.is_fully_addressable:
                return x
            if isinstance(x, jax.Array) and getattr(x.sharding, 'mesh', None) == mesh and getattr(x.sharding, 'spec', None) == pspec:
                return x
            if not isinstance(x, (np.ndarray, jax.Array)) or x.ndim == 0:
                return x
            sharding = sharding_utils.get_sharding(x, mesh=mesh, pspec=pspec)
            with jax.transfer_guard('allow'):
                placed = jax.device_put(np.asarray(x), sharding)
            if placed.shape != tuple(x.shape):
                raise ValueError(f'Batch placement changed shape {tuple(x.shape)} -> {placed.shape}')
            return placed
        return jax.tree.map(place, input_data)

    shard_input.__wrapped__ = original
    sharding_utils.shard_input = shard_input
    # rl_cluster imported the module, not the function, so the attribute swap is enough; assert it.
    from tunix.rl import rl_cluster
    assert rl_cluster.sharding_utils.shard_input is shard_input
    print('GEMMA_SHARD_INPUT_FIX installed: host-replicated batches placed with jax.device_put', flush=True)
    return shard_input
