"""Per-token behavior sampling for MaxText OfflineEngine @ cc79eb8 (experiment gemma4-behavior-sampling-east5-20261009).

Why a patch is needed (read from the pinned source, offline_engine.py sha de13b627, maxengine.py sha 0370927f):
  * MaxEngine's own `decode_sampling_strategy=weighted` draws `jax.random.categorical(rng, logits / temperature)` over the
    full vocabulary (no top-k/top-p), which is the right distribution, BUT OfflineEngine never advances its key:
    InferenceWorker.decode() passes the same `self.rng` to every generate() call and PrefillHelper passes the same
    `self.rng` to every prefill. Every decode step would reuse identical Gumbel noise per slot, and all 8 copies of a
    prompt would get the same first token. Those are not i.i.d. samples.
  * The engine exposes only the chosen-token log-prob; entropy and stop probability are not computed.

What this module does (the shared runtime files on the TPU hosts are NOT modified; this file is shipped with each worker
and its sha256 is recorded in the protocol manifest):
  * Calls the unmodified MaxEngine.prefill / insert / generate with algorithm='greedy' (the engine-internal argmax is a
    supported, validated path). In 'weighted' mode it then REPLACES the next token with
        categorical(key(seed, uid, t), logits / T)       over the full vocabulary, T = temperature,
    using the SAME logits the engine computed (decode_state['logits'] / prefix['logits']) before the next step consumes
    the token, and recomputes the chosen-token log-prob with MaxText's own log_prob_of_chosen_token. The KV cache of
    step t+1 is computed from the replaced token, so the sequence is a proper ancestral sample.
    key(seed, uid, t) = fold_in(fold_in(PRNGKey(seed), uid), t): independent of slot, batch composition, topology and
    scheduling; seed = per-sample seed (0..7), uid = question id, t = completion token index.
  * From the same logits it computes, per token, the full-distribution entropy H = -sum p log p and the stop probability
    p(1) + p(106) at temperature 1 (softmax of the raw logits).
  * mode='greedy' keeps the engine's argmax token. stats_on=False runs the exact upstream calls with no extra outputs;
    the worker's first attempt compares greedy tokens with stats_on False vs True (patch-verification.json).
"""
import functools
import numpy as np
import jax
import jax.numpy as jnp
from maxtext.inference import inference_utils

PATCH_VERSION = 'behavior-sampling-v1'


def _key(seed, uid, t):
  return jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed), uid), t)


def _stats(logits2d, stop_ids):
  lsm = jax.nn.log_softmax(logits2d.astype(jnp.float32), axis=-1)
  p = jnp.exp(lsm)
  entropy = -jnp.sum(p * lsm, axis=-1)
  stop = sum(p[:, s] for s in stop_ids)
  return entropy, stop


class Runner:
  """Synchronous continuous batching over an OfflineEngine's worker (same scheduling as the existing sync patch)."""

  def __init__(self, offline_engine, temperature, stop_ids, chunk=None):
    self.w = offline_engine.worker
    self.engine = self.w.engine
    self.temperature = float(temperature)
    self.stop_ids = tuple(int(x) for x in stop_ids)
    self.batch = int(self.w.decode_batch_size)
    self.chunk = int(chunk or self.w.min_decode_steps)

  def _replicated(self, *xs):
    # Host-fetched per-token outputs are replicated on every process (multi-host np.asarray needs addressable data).
    return tuple(jax.lax.with_sharding_constraint(x, self.engine.replicated_sharding) for x in xs)

  @functools.partial(jax.jit, static_argnums=(0,), static_argnames=('mode', 'stats_on'), donate_argnames=('decode_state',))
  def _prefill(self, params, tokens, slot, true_length, decode_state, seed, uid, *, mode, stats_on):
    rng = jax.random.PRNGKey(0)  # unused by the engine for algorithm='greedy'
    if not stats_on:
      prefix, first = self.engine.prefill(params=params, padded_tokens=tokens, true_length=true_length, rng=rng, algorithm=mode)
      decode_state = self.engine.insert(prefix, decode_state, slot)
      z = jnp.zeros((1,), jnp.float32)
      return (decode_state,) + self._replicated(prefix['tokens'][:, 0], first.log_prob[:, 0], z, z)
    prefix, first = self.engine.prefill(params=params, padded_tokens=tokens, true_length=true_length, rng=rng, algorithm='greedy')
    logits = prefix['logits']  # [1, 1, V], replicated, the logits of the first completion token
    if mode == 'weighted':
      tok = jax.random.categorical(_key(seed, uid, 0), logits[:, 0, :] / self.temperature).astype(prefix['tokens'].dtype)[:, None]
      lp = inference_utils.log_prob_of_chosen_token(logits, tok)
      prefix = dict(prefix)
      prefix['tokens'] = tok
      prefix['token_logp'] = lp
    else:
      tok = prefix['tokens']
      lp = first.log_prob
    decode_state = self.engine.insert(prefix, decode_state, slot)
    entropy, stop = _stats(logits[:, 0, :], self.stop_ids)
    return (decode_state,) + self._replicated(tok[:, 0], lp[:, 0], entropy, stop)

  @functools.partial(jax.jit, static_argnums=(0,), static_argnames=('mode', 'stats_on'), donate_argnames=('decode_state',))
  def _decode(self, params, decode_state, seeds, uids, *, mode, stats_on):
    rng = jax.random.PRNGKey(0)
    if not stats_on:
      ds, res = self.engine.generate(params, decode_state, rng=rng, algorithm=mode)
      z = jnp.zeros((self.batch,), jnp.float32)
      return (ds,) + self._replicated(ds['tokens'][:, 0], res.log_prob[:, 0], z, z)
    ds, res = self.engine.generate(params, decode_state, rng=rng, algorithm='greedy')
    logits = ds['logits']  # [B, 1, V], replicated, the logits the next token is drawn from
    if mode == 'weighted':
      pos = ds['generated_tokens'][:, 0]  # completion index of the token produced by this step
      keys = jax.vmap(_key)(seeds, uids, pos)
      tok = jax.vmap(lambda k, l: jax.random.categorical(k, l / self.temperature))(keys, logits[:, 0, :])
      tok = tok.astype(ds['tokens'].dtype)[:, None]
      lp = inference_utils.log_prob_of_chosen_token(logits, tok)
      ds = dict(ds)
      ds['tokens'] = tok
      ds['token_logp'] = lp
    else:
      tok = ds['tokens']
      lp = res.log_prob
    entropy, stop = _stats(logits[:, 0, :], self.stop_ids)
    return (ds,) + self._replicated(tok[:, 0], lp[:, 0], entropy, stop)

  def run(self, items, mode='weighted', stats_on=True, max_new=None):
    """items: dicts with id, tokens (padded int32), true_length, seed, uid. Returns id -> per-token lists (incl. stop token)."""
    w = self.w
    max_new = int(max_new or w.max_decode_length)
    out = {it['id']: dict(tokens=[], logprob=[], entropy=[], stop_prob=[], done=False) for it in items}
    free = list(range(self.batch))[::-1]
    slot_item = {}
    seeds = np.zeros(self.batch, np.int32)
    uids = np.zeros(self.batch, np.int32)

    def emit(id_, t, lp, e, s):
      o = out[id_]
      if o['done']:
        return True
      o['tokens'].append(int(t)); o['logprob'].append(float(lp)); o['entropy'].append(float(e)); o['stop_prob'].append(float(s))
      if int(t) in self.stop_ids or len(o['tokens']) >= max_new:
        o['done'] = True
      return o['done']

    queue = list(items)
    while queue or slot_item:
      while queue and free:
        it = queue.pop(0)
        slot = free.pop()
        w.decode_state, t, lp, e, s = self._prefill(w.params, it['tokens'], slot, int(it['true_length']), w.decode_state,
                                                     np.int32(it['seed']), np.int32(it['uid']), mode=mode, stats_on=stats_on)
        seeds[slot] = it['seed']; uids[slot] = it['uid']
        t, lp, e, s = (np.asarray(x).reshape(-1)[0] for x in (t, lp, e, s))
        if emit(it['id'], t, lp, e, s):
          free.append(slot)
        else:
          slot_item[slot] = it['id']
      if not slot_item:
        continue
      steps = []
      for _ in range(self.chunk):
        w.decode_state, t, lp, e, s = self._decode(w.params, w.decode_state, seeds.copy(), uids.copy(), mode=mode, stats_on=stats_on)
        steps.append((t, lp, e, s))
      jax.block_until_ready(steps[-1][0])
      for t, lp, e, s in steps:
        t, lp, e, s = (np.asarray(x) for x in (t, lp, e, s))
        for slot, id_ in list(slot_item.items()):
          if emit(id_, t[slot], lp[slot], e[slot], s[slot]):
            del slot_item[slot]
            free.append(slot)
    return out
