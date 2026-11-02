"""CPU tests for the phased decode loop (sampler.DECODE_WINDOW / model.decode_attend_len)."""

import types

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen3vl import model
from qwen3vl import sampler


def _tiny_sampler(cache_size):
  config = model.ModelConfig(
      num_layers=2, vocab_size=64, embed_dim=32, hidden_dim=48, num_heads=4,
      head_dim=8, num_kv_heads=2, rope_theta=1_000_000, norm_eps=1e-6,
      param_dtype=jnp.float32, decoder_attention_backend='xla',
  )
  qwen = model.Qwen3VL(config, rngs=nnx.Rngs(3))
  keys = iter(jax.random.split(jax.random.key(7), 64))
  nnx.update(qwen, jax.tree.map(
      lambda x: (0.3 * jax.random.normal(next(keys), x.shape)).astype(x.dtype)
      if x.ndim > 1 else x,
      nnx.state(qwen, nnx.Param)))
  processor = types.SimpleNamespace(
      tokenizer=types.SimpleNamespace(pad_token_id=0, eos_token_id=2))
  return sampler.Qwen3VLSampler(qwen, processor, cache_size)


def _generate(monkeypatch, window, eos, seed=0):
  monkeypatch.setattr(sampler, 'DECODE_WINDOW', window)
  cache_size, seq_len = 40, 8
  s = _tiny_sampler(cache_size)
  real = [8, 5, 3, 1]
  batch = len(real)
  rng = np.random.default_rng(0)
  tokens = np.zeros((batch, seq_len), np.int32)
  valid = np.zeros((batch, seq_len), np.int32)
  positions = np.zeros((batch, seq_len), np.int32)
  for row, n in enumerate(real):
    tokens[row, seq_len - n:] = rng.integers(3, 64, n)
    valid[row, seq_len - n:] = 1
    positions[row, seq_len - n:] = np.arange(n)
  eos_ids = jnp.asarray(eos, jnp.int32)
  state = s._prefill(
      input_ids=tokens, attention_mask=valid,
      positions_3d=jnp.broadcast_to(jnp.asarray(positions), (3, batch, seq_len)),
      total_sampling_steps=cache_size, vision_grid=None, pixel_values=None,
      sampling_mode='sampling', temperature=1.0, top_p=1.0, top_k=None,
      eos_ids=eos_ids, forbidden_token_ids=None, seed=jax.random.PRNGKey(seed),
      include_logits=False, include_sampled_logprobs=True,
  )
  out = jax.jit(s._decode_fn)(s._flattened_model_state, state, eos_ids)
  return (int(out.decoding_step), np.asarray(out.token_buffer),
          np.asarray(out.token_valid_mask), np.asarray(out.sampled_logprobs_buffer),
          np.asarray(out.done))


@pytest.mark.parametrize('eos', [[-1], [5, 9]])
@pytest.mark.parametrize('window', [8, 12, 16, 40])
def test_windowed_decode_matches_full_cache_decode(monkeypatch, window, eos) -> None:
  ref = _generate(monkeypatch, 0, eos)
  got = _generate(monkeypatch, window, eos)
  if eos == [-1]:
    assert ref[0] == 40 - 1  # no stop: every step runs to the buffer end
  assert ref[0] == got[0]
  _, ref_tokens, ref_valid, ref_logps, ref_done = ref
  _, tokens, valid, logps, done = got
  np.testing.assert_array_equal(tokens, ref_tokens)
  np.testing.assert_array_equal(valid, ref_valid)
  np.testing.assert_array_equal(done, ref_done)
  # Not bit-identical: the softmax sums over a shorter key axis group the
  # (identical) nonzero terms differently; f32 rounding level only.
  np.testing.assert_allclose(logps, ref_logps, rtol=1e-5, atol=1e-5)


def test_decode_attend_len_only_reads_the_prefix(monkeypatch) -> None:
  """Inside decode_attend_len(W) the attention ignores slots >= W (garbage there is harmless)."""
  config = model.ModelConfig(
      num_layers=1, vocab_size=64, embed_dim=32, hidden_dim=48, num_heads=4,
      head_dim=8, num_kv_heads=2, rope_theta=1_000_000, norm_eps=1e-6,
      param_dtype=jnp.float32, decoder_attention_backend='xla',
  )
  attention = model.Attention(config, rngs=nnx.Rngs(0), param_dtype=jnp.float32)
  monkeypatch.setattr(model, 'KV_WRITE_MODE', 'shared_cond')
  batch, slots, end = 2, 16, 5
  hidden = jax.random.normal(jax.random.key(2), (batch, 1, config.embed_dim))
  positions = jnp.full((3, batch, 1), end, jnp.int32)
  k = jax.random.normal(jax.random.key(3), (batch, slots, 2, 8))
  v = jax.random.normal(jax.random.key(4), (batch, slots, 2, 8))
  mask = (jnp.arange(slots)[None, None, :] <= end) & jnp.ones((batch, 1, 1), bool)

  def run(k, v, attend_len):
    cache = {'k': k, 'v': v, 'end_index': jnp.full((batch,), end, jnp.int32)}
    if attend_len is None:
      return attention.block(hidden, positions, cache, mask)
    with model.decode_attend_len(attend_len):
      return attention.block(hidden, positions, cache, mask)

  ref_cache, ref = run(k, v, None)
  junk_k = k.at[:, 8:].set(1e6)
  junk_v = v.at[:, 8:].set(jnp.nan)
  got_cache, got = run(junk_k, junk_v, 8)
  np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
  # The full-size cache is still written at the cursor and kept beyond W.
  assert got_cache['k'].shape == (batch, slots, 2, 8)
  np.testing.assert_array_equal(np.asarray(got_cache['k'][:, :8]),
                                np.asarray(ref_cache['k'][:, :8]))
  assert bool(jnp.isnan(got_cache['v'][:, 8:]).all())
