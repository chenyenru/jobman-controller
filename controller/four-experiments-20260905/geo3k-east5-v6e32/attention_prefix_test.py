"""CPU oracle tests only; these do not authorize a live attention replacement."""
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

import attention_prefix as candidate


class AttentionPrefixTest(unittest.TestCase):
    def setUp(self):
        self.enabled = patch.object(candidate, 'FAST_PATH', True)
        self.enabled.start()
        self.addCleanup(self.enabled.stop)
        self.buckets = patch.object(candidate, 'PREFIX_LENGTHS', (8, 16, 24))
        self.buckets.start()
        self.addCleanup(self.buckets.stop)

    def inputs(self, dtype, heads=4):
        rng = np.random.default_rng(84)
        q = jnp.asarray(rng.normal(size=(2, 1, heads, 16)), dtype)
        k = jnp.asarray(rng.normal(size=(2, 32, 2, 16)), dtype)
        v = jnp.asarray(rng.normal(size=k.shape), dtype)
        return q, k, v

    def masks(self):
        for last in (0, 7, 8, 15, 16, 23, 24, 31):
            mask = np.arange(32)[None, None, None, :] <= np.array([last, max(0, last - 4)])[:, None, None, None]
            mask[0, ..., 1:3] = False  # non-prefix validity, including left padding
            yield jnp.asarray(mask)
        yield jnp.zeros((2, 1, 1, 32), jnp.bool_)
        mixed = np.ones((2, 1, 1, 32), bool)
        mixed[0] = False
        yield jnp.asarray(mixed)

    def test_bucket_coverage_and_empty_row_fallback(self):
        lengths = (8, 16, 24, 32)
        for mask in self.masks():
            selected = int(candidate.prefix_bucket(mask, lengths))
            self.assertFalse(np.asarray(mask)[..., lengths[selected]:].any())
            if not np.asarray(mask).reshape(2, 32).any(axis=1).all():
                self.assertEqual(selected, 3)

    def test_output_oracle_all_masks_and_gqa(self):
        for dtype in (jnp.float32, jnp.bfloat16):
            for heads in (2, 4, 8):
                q, k, v = self.inputs(dtype, heads)
                reference = jax.jit(jax.nn.dot_product_attention)
                optimized = jax.jit(candidate.dot_product_attention)
                for mask in self.masks():
                    expected = reference(q, k, v, mask=mask, scale=0.25)
                    actual = optimized(q, k, v, mask=mask, scale=0.25)
                    np.testing.assert_array_equal(np.asarray(expected), np.asarray(actual))

    def test_masked_nonfinite_values_and_keys(self):
        q, k, v = self.inputs(jnp.bfloat16)
        mask = next(self.masks())
        for name in ('key', 'value'):
            other = k if name == 'key' else v
            other = other.at[:, 20, :, :].set(jnp.nan)
            args = (q, other, v) if name == 'key' else (q, k, other)
            expected = jax.jit(jax.nn.dot_product_attention)(*args, mask=mask)
            actual = jax.jit(candidate.dot_product_attention)(*args, mask=mask)
            # NumPy does not recognize ml_dtypes bf16 NaNs for equal_nan.
            np.testing.assert_array_equal(np.asarray(expected, dtype=np.float32),
                                          np.asarray(actual, dtype=np.float32))

    def test_gradients_against_oracle(self):
        q, k, v = self.inputs(jnp.bfloat16)
        mask = list(self.masks())[2]
        def loss(fn, a, b, c):
            out = fn(a, b, c, mask=mask, scale=0.25)
            return jnp.sum(out ** 2)
        expected = jax.jit(jax.grad(lambda a, b, c: loss(jax.nn.dot_product_attention, a, b, c), argnums=(0, 1, 2)))(q, k, v)
        actual = jax.jit(jax.grad(lambda a, b, c: loss(candidate.dot_product_attention, a, b, c), argnums=(0, 1, 2)))(q, k, v)
        for a, b in zip(expected, actual):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_production_shapes_and_bucket_boundaries(self):
        rng = np.random.default_rng(129)
        with patch.object(candidate, 'PREFIX_LENGTHS', (1536, 2048, 2560)):
            for batch in (1, 2):
                for dtype in (jnp.float32, jnp.bfloat16):
                    q = jnp.asarray(rng.normal(size=(batch, 1, 16, 128)), dtype)
                    k = jnp.asarray(rng.normal(size=(batch, 3072, 8, 128)), dtype)
                    v = jnp.asarray(rng.normal(size=k.shape), dtype)
                    reference = jax.jit(jax.nn.dot_product_attention)
                    optimized = jax.jit(candidate.dot_product_attention)
                    for last in (1024, 1535, 1536, 2047, 2048, 2559, 2560, 3071):
                        mask = np.arange(3072)[None, None, None, :] <= (last - 13 * np.arange(batch))[:, None, None, None]
                        mask[..., :253] = False
                        if batch == 2:
                            mask[1, ..., 371:389] = False
                        mask = jnp.asarray(mask)
                        expected = reference(q, k, v, mask=mask, scale=128 ** -0.5)
                        actual = optimized(q, k, v, mask=mask, scale=128 ** -0.5)
                        np.testing.assert_array_equal(np.asarray(expected), np.asarray(actual))

    def test_prefill_and_disabled_fallback(self):
        q, k, v = self.inputs(jnp.float32)
        q = jnp.concatenate((q, q), axis=1)
        expected = jax.nn.dot_product_attention(q, k, v)
        actual = candidate.dot_product_attention(q, k, v)
        np.testing.assert_array_equal(np.asarray(expected), np.asarray(actual))
        with patch.object(candidate, 'FAST_PATH', False):
            q = q[:, :1]
            expected = jax.nn.dot_product_attention(q, k, v)
            actual = candidate.dot_product_attention(q, k, v)
            np.testing.assert_array_equal(np.asarray(expected), np.asarray(actual))


if __name__ == '__main__':
    unittest.main()
