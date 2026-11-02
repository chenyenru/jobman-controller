"""Candidate for shared global parity batches; never use for local training data."""
import numpy as np
import jax
from jax.sharding import NamedSharding, PartitionSpec


def shared_global_input(value, mesh, data_sharding_axis):
    if not isinstance(value, np.ndarray) or value.ndim != 2:
        raise ValueError('Parity input must be a complete host rank-two array')
    if value.shape[0] != 16 or value.dtype != np.int32:
        raise ValueError('Parity input requires exactly 16 int32 rows')
    spec = PartitionSpec(*data_sharding_axis)
    for i, axis in enumerate(spec):
        axes = () if axis is None else (axis,) if isinstance(axis, str) else axis
        divisor = np.prod([mesh.shape[name] for name in axes], dtype=int)
        if i >= value.ndim or value.shape[i] % divisor:
            raise ValueError('Global parity shape is incompatible with mesh')
    with jax.transfer_guard('allow'):
        result = jax.make_array_from_callback(value.shape, NamedSharding(mesh, spec), lambda index: value[index])
    if result.shape != value.shape:
        raise ValueError('Global parity shape changed')
    return result
