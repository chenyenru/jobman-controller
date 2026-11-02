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

PATCH_VERSION = 'behavior-sampling-v6'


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
    self.check_steps = False
    self.step_checks = 0
    self.step_token_mismatches = 0
    self.step_logprob_maxdiff = 0.0

  def _replicated(self, *xs):
    # Host-fetched per-token outputs are replicated on every process (multi-host np.asarray needs addressable data).
    return tuple(jax.lax.with_sharding_constraint(x, self.engine.replicated_sharding) for x in xs)

  # v2 (2026-10-09): the model forward programs (_prefill_step, _decode_step) are the upstream calls only and are the SAME
  # compiled executables whether or not the patch is enabled. v1 computed the statistics inside the decode program; the
  # greedy A/B on the first attempt then diverged within 256 tokens (different XLA program -> different bf16 numerics).
  # Token replacement and statistics now run in separate small programs (_prefill_post, _decode_post) that only read the
  # logits stored in decode_state and rewrite decode_state['tokens'] / ['token_logp'] before the next forward step.

  @functools.partial(jax.jit, static_argnums=(0,), donate_argnames=('decode_state',))
  def _prefill_step(self, params, tokens, slot, true_length, decode_state):
    """Upstream PrefillProcessor._process (engine.prefill + engine.insert), greedy first token."""
    prefix, first = self.engine.prefill(params=params, padded_tokens=tokens, true_length=true_length, rng=jax.random.PRNGKey(0), algorithm='greedy')
    decode_state = self.engine.insert(prefix, decode_state, slot)
    return (decode_state,) + self._replicated(prefix['tokens'][:, 0], first.log_prob[:, 0])

  @functools.partial(jax.jit, static_argnums=(0,), donate_argnames=('decode_state',))
  def _decode_step(self, params, decode_state):
    """Upstream InferenceWorker._jitted_generate_fn (engine.generate), greedy."""
    ds, res = self.engine.generate(params, decode_state, rng=jax.random.PRNGKey(0), algorithm='greedy')
    return (ds,) + self._replicated(ds['tokens'][:, 0], res.log_prob[:, 0])

  @functools.partial(jax.jit, static_argnums=(0,), static_argnames=('mode',), donate_argnames=('decode_state',))
  def _decode_post(self, decode_state, seeds, uids, *, mode):
    """Next token (all slots) from decode_state['logits'], the logits the last forward step produced."""
    ds = dict(decode_state)
    logits = ds['logits']  # [B, 1, V], replicated
    if mode == 'weighted':
      pos = ds['generated_tokens'][:, 0]  # completion index of the token being chosen
      keys = jax.vmap(_key)(seeds, uids, pos)
      tok = jax.vmap(lambda k, l: jax.random.categorical(k, l / self.temperature))(keys, logits[:, 0, :])
      tok = tok.astype(ds['tokens'].dtype)[:, None]
      ds['tokens'] = tok
    else:
      tok = ds['tokens']
    lp = inference_utils.log_prob_of_chosen_token(logits, tok)
    if 'token_logp' in ds and mode == 'weighted':
      ds['token_logp'] = lp.astype(ds['token_logp'].dtype)
    entropy, stop = _stats(logits[:, 0, :], self.stop_ids)
    return (ds,) + self._replicated(tok[:, 0], lp[:, 0], entropy, stop)

  def _prefill(self, params, tokens, slot, true_length, decode_state, seed, uid, *, mode, stats_on):
    decode_state, t, lp = self._prefill_step(params, tokens, slot, true_length, decode_state)
    if not stats_on:
      return decode_state, t, lp, np.zeros(1, np.float32), np.zeros(1, np.float32)
    # After insert, decode_state['logits'][slot] holds the first-token logits and generated_tokens[slot] == 0, so the
    # whole-batch post program redraws only this slot (other slots keep their pending token: mask by slot).
    seeds = np.zeros(self.batch, np.int32); uids = np.zeros(self.batch, np.int32); seeds[slot] = seed; uids[slot] = uid
    decode_state, t2, lp2, e2, s2 = self._slot_post(decode_state, seeds, uids, np.int32(slot), mode=mode)
    return decode_state, t2, lp2, e2, s2

  @functools.partial(jax.jit, static_argnums=(0,), static_argnames=('mode',), donate_argnames=('decode_state',))
  def _slot_post(self, decode_state, seeds, uids, slot, *, mode):
    ds = dict(decode_state)
    logits = jax.lax.dynamic_index_in_dim(ds['logits'], slot, 0, keepdims=True)  # [1, 1, V]
    if mode == 'weighted':
      tok = jax.random.categorical(_key(seeds[slot], uids[slot], 0), logits[:, 0, :] / self.temperature).astype(ds['tokens'].dtype)[:, None]
      ds['tokens'] = jax.lax.dynamic_update_index_in_dim(ds['tokens'], tok, slot, 0)
    else:
      tok = jax.lax.dynamic_index_in_dim(ds['tokens'], slot, 0, keepdims=True)
    lp = inference_utils.log_prob_of_chosen_token(logits, tok)
    if 'token_logp' in ds and mode == 'weighted':
      ds['token_logp'] = jax.lax.dynamic_update_index_in_dim(ds['token_logp'], lp.astype(ds['token_logp'].dtype), slot, 0)
    entropy, stop = _stats(logits[:, 0, :], self.stop_ids)
    return (ds,) + self._replicated(tok[:, 0], lp[:, 0], entropy, stop)

  def _decode(self, params, decode_state, seeds, uids, *, mode, stats_on):
    decode_state, t, lp = self._decode_step(params, decode_state)
    if not stats_on:
      return decode_state, t, lp, np.zeros(self.batch, np.float32), np.zeros(self.batch, np.float32)
    out = self._decode_post(decode_state, seeds, uids, mode=mode)
    if mode == 'greedy' and self.check_steps:
      # Exact per-step check: the post program must return the forward step's own greedy token and log-prob.
      self.step_checks += 1
      self.step_token_mismatches += int((np.asarray(out[1]) != np.asarray(t)).sum())
      self.step_logprob_maxdiff = max(self.step_logprob_maxdiff, float(np.abs(np.asarray(out[2]) - np.asarray(lp)).max()))
    return out

  def reset_state(self):
    """Zero every decode-state buffer in place, leaf by leaf (donated, each keeps its own sharding), so a verification run
    does not depend on what a previous run left in other slots. v3 re-ran init_decode_state (second full state allocated
    before the first was released: OOM at batch 32); v4 zeroed the whole tree in one program, which failed because some
    leaves live on a single device."""
    ds = self.w.decode_state
    self.w.decode_state = None
    leaves, tree = jax.tree_util.tree_flatten(ds)
    del ds
    out = []
    for i in range(len(leaves)):
      x = leaves[i]
      leaves[i] = None
      if isinstance(x, jax.Array):
        # init_decode_state leaves some small leaves (e.g. generated_tokens) uncommitted on one device; the engine's own
        # programs replicate them, so a single-device leaf is reset as replicated (v5 kept device [0] -> incompatible devices).
        target = x.sharding if len(x.sharding.device_set) > 1 else self.engine.replicated_sharding
        x = jax.jit(jnp.zeros_like, out_shardings=target, donate_argnums=(0,))(x)
      out.append(x)
    self.w.decode_state = jax.tree_util.tree_unflatten(tree, out)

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
