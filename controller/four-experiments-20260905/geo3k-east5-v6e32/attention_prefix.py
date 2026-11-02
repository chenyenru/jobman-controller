# Copyright 2019 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted GQA core; QK prefix dispatch added for an unintegrated candidate.

"""Unintegrated decode-QK candidate; production remains disabled by default.

Skip only the provably masked suffix in QK, then restore the original score
shape BEFORE scale, masking, fp32 softmax, bf16 probability rounding, and AV.
AV still reads the complete cache, including non-finite masked values. This is
not Flash attention and does not change cache layout or attention reductions.

The dense oracle and GQA layout are pinned to JAX 0.9.2:
https://github.com/jax-ml/jax/blob/jax-v0.9.2/jax/_src/nn/functions.py
A CPU pass is not TPU parity or a performance claim. Do not enable in production
without same-policy full-length sampling parity and a measured TPU speedup.
"""
import functools
import hashlib
import inspect

import jax
import jax.numpy as jnp

FAST_PATH = False
PREFIX_LENGTHS = (1536, 2048, 2560)


@functools.lru_cache(maxsize=1)
def _check_audited_jax():
    from jax._src.nn import functions
    expected = {
        '_dot_product_attention_core': '808b6f113cc52d97dfd1b50017f28f6f859f786e92162a4386414a8e273ae55f',
        '_dot_product_attention_xla': 'c47f1733e475b9c6b081415ec3655a0c1d646a426c51204f2329fb524caaa177',
    }
    if jax.__version__ != '0.9.2':
        raise RuntimeError('Attention prefix candidate requires audited JAX 0.9.2')
    for name, digest in expected.items():
        if hashlib.sha256(inspect.getsource(getattr(functions, name)).encode()).hexdigest() != digest:
            raise RuntimeError('Audited attention oracle changed: ' + name)


def prefix_bucket(mask, lengths):
    """Choose one common prefix covering every valid key; empty rows use full.

    mask: Boolean [batch, 1, 1, cache_size]. Per-row holes and different cursors
    are supported. A last-position valid key and any entirely masked row select
    the complete cache. No cursor can be used as an unchecked slice index.
    """
    size = mask.shape[-1]
    valid = jnp.any(mask, axis=(1, 2))
    required = jnp.max(jnp.where(valid, jnp.arange(size) + 1, 0))
    required = jnp.where(jnp.any(~jnp.any(valid, axis=-1)), size, required)
    return jnp.sum(required > jnp.asarray(lengths[:-1], dtype=jnp.int32))


def dot_product_attention(query, key, value, *, mask=None, scale=None):
    """Drop-in for this model's boolean-mask dense call, disabled by default.

    Only bf16, single-token decode with a shared per-row head mask uses
    the candidate. Float32 showed tiny CPU rounding differences and is left on
    the oracle. Prefill, unsupported types, and unmasked calls also keep the JAX
    oracle. The public function intentionally does not accept extra DPA options.
    """
    oracle = functools.partial(jax.nn.dot_product_attention, mask=mask, scale=scale)
    if not FAST_PATH:
        return oracle(query, key, value)
    if (query.ndim != 4 or key.ndim != 4 or value.ndim != 4
            or query.shape[1] != 1 or key.shape != value.shape
            or query.shape[0] != key.shape[0]
            or query.shape[-1] != key.shape[-1]
            or query.shape[2] % key.shape[2]
            or query.dtype != jnp.bfloat16
            or query.dtype != key.dtype or key.dtype != value.dtype
            or mask is None or mask.dtype != jnp.bool_
            or mask.shape != (query.shape[0], 1, 1, key.shape[1])):
        return oracle(query, key, value)
    _check_audited_jax()
    size = key.shape[1]
    lengths = tuple(sorted({size, *(n for n in PREFIX_LENGTHS if 0 < n < size)}))
    selected = prefix_bucket(mask, lengths)
    factor = query.shape[-1] ** -0.5 if scale is None else scale
    batch, time, heads, width = query.shape
    kv_heads = key.shape[2]
    groups = heads // kv_heads
    grouped_query = query.reshape(batch, time, kv_heads, groups, width)
    precision = (jax.lax.DotAlgorithmPreset.BF16_BF16_F32
                 if query.dtype == jnp.bfloat16 else None)

    def core(q):
        def qk_prefix(length):
            def compute(operands):
                q_arg, k_arg = operands
                scores = jnp.einsum('BTNH,BSNH->BNTS', q_arg, k_arg[:, :length],
                                    precision=precision, preferred_element_type=jnp.float32)
                return jnp.pad(scores, ((0, 0), (0, 0), (0, 0), (0, size - length)))
            return compute
        logits = jax.lax.switch(selected, tuple(qk_prefix(n) for n in lengths), (q, key))
        logits = logits * jnp.asarray(factor, dtype=logits.dtype)
        negative = jnp.asarray(-0.7 * jnp.finfo(logits.dtype).max, dtype=logits.dtype)
        padded_logits = jnp.where(mask, logits, negative).astype(jnp.float32)
        probabilities = jax.nn.softmax(padded_logits, axis=-1).astype(key.dtype)
        return jnp.einsum('BNTS,BSNH->BTNH', probabilities, value)

    result = jax.vmap(core, in_axes=3, out_axes=3)(grouped_query)
    return result.reshape(batch, time, heads, width)
