import hashlib
import importlib.util
from pathlib import Path
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import kv_update_decode_only as candidate

source = Path('/home/rebecca/controller/four-experiments-20260905/geo3k-east5-v6e32/kv_update.py')
assert hashlib.sha256(source.read_bytes()).hexdigest() == 'd9ca50ab8eeb735655b613daf3f2c80cfb2cc9f4d810abb2a08f17f54e791298'
spec = importlib.util.spec_from_file_location('verified_original_helper', source)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
baseline.FAST_PATH = False


class DecodeOnlyTests(unittest.TestCase):
    def tearDown(self):
        candidate.FAST_PATH = False
        jax.clear_caches()

    def arrays(self, width, dtype):
        shape = (8, 3072, 2, 128)
        values = (np.arange(np.prod(shape), dtype=np.int32) % 199 - 99).reshape(shape)
        cache = jnp.asarray(values, dtype=dtype)
        update = -cache[:, :width] + jnp.asarray(1, dtype=dtype)
        return cache, update

    def test_full_capacity_decode_and_prefill_exact(self):
        candidate.FAST_PATH = True
        for width in (1, 1024):
            for dtype in (jnp.float32, jnp.bfloat16):
                cache, update = self.arrays(width, dtype)
                for indices in ([0]*8, [1024]*8, [3070]*8, [3071]*8,
                                [0, 1, 1024, 1025, 2048, 3069, 3070, 3071]):
                    with self.subTest(width=width, dtype=str(dtype), indices=indices):
                        cursor = jnp.asarray(indices, dtype=jnp.int32)
                        expected = jax.jit(baseline.update_kv_cache)(cache, update, cursor)
                        actual = jax.jit(candidate.update_kv_cache)(cache, update, cursor)
                        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    def test_prefill_trace_is_the_original_trace(self):
        cache = jax.ShapeDtypeStruct((8, 3072, 2, 128), jnp.bfloat16)
        update = jax.ShapeDtypeStruct((8, 1024, 2, 128), jnp.bfloat16)
        cursor = jax.ShapeDtypeStruct((8,), jnp.int32)
        expected = str(jax.make_jaxpr(baseline.update_kv_cache)(cache, update, cursor))
        for enabled in (False, True):
            candidate.FAST_PATH = enabled
            actual = str(jax.make_jaxpr(candidate.update_kv_cache)(cache, update, cursor))
            self.assertEqual(actual, expected)

    def test_eight_device_sharding_and_cache_ownership(self):
        self.assertEqual(len(jax.devices()), 8)
        candidate.FAST_PATH = True
        mesh = Mesh(np.asarray(jax.devices()), ('fsdp',))
        layout = NamedSharding(mesh, P('fsdp', None, None, None))
        cursor_layout = NamedSharding(mesh, P('fsdp'))
        cache, update = self.arrays(1, jnp.bfloat16)
        cache, update = [jax.device_put(x, layout) for x in (cache, update)]
        cursors = jax.device_put(jnp.full((8,), 2047, dtype=jnp.int32), cursor_layout)
        compiled = jax.jit(candidate.update_kv_cache,
            in_shardings=(layout, layout, cursor_layout), out_shardings=layout)
        result = compiled(cache, update, cursors)
        expected = jax.jit(baseline.update_kv_cache)(cache, update, cursors)
        np.testing.assert_array_equal(np.asarray(result), np.asarray(expected))
        self.assertEqual(len(result.addressable_shards), 8)
        for shard in result.addressable_shards:
            self.assertEqual(shard.data.shape, (1, 3072, 2, 128))
            np.testing.assert_array_equal(np.asarray(shard.data), np.asarray(expected)[shard.index])


if __name__ == '__main__':
    unittest.main(verbosity=2)
