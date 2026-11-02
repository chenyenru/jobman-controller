"""Staged grouped decode, never installed into production automatically.

Model forwards use a larger interleaved batch, but each original group retains
its scalar sampling key and complete eight-row random-array contract. Callers
must pass full production parity, memory and speed gates before using it.
"""
import jax
import jax.numpy as jnp

from grouped_state import active_groups, group_major_to_packed, packed_to_group_major, select_active_rows


def make_grouped_decode(model_forward, sample_token, *, retain_finished_cache=True):
    """Build a pure decoder using the existing model and token-sampling call.

    model_forward(params, last_tokens, positions_3d, cache, valid_mask) returns
    logits[B,1,V], cache. sample_token has Qwen3VLSampler._sample_token's API.
    Both callables are captured once, outside JIT compilation.

    Strict cache retention is the default for callers comparing or returning
    full sampling states. Set retain_finished_cache=False only when final KV is
    discarded: completed groups' cache may evolve, while terminal token/mask/
    logprob histories, positions, done flags, RNG keys and clocks stay exact.
    """
    if type(retain_finished_cache) is not bool:
        raise ValueError('retain_finished_cache must be a static boolean')

    def decode(params, grouped, eos_ids):
        static = grouped.static
        groups = grouped.num_groups
        if grouped.keys.shape != (groups, 2) or grouped.keys.dtype != jnp.uint32:
            raise ValueError('Grouped production decode requires one legacy scalar PRNG key per group')

        def condition(state):
            return ((state.decoding_step < static.total_sampling_steps - 1)
                    & jnp.any(~state.rows['done']))

        def step(state):
            rows = state.rows
            clock = state.decoding_step
            count = rows['token_buffer'].shape[0]
            active = active_groups(rows['done'], groups)
            last_tokens = rows['token_buffer'][:, clock].reshape(count, 1)
            pos = rows['next_position'][:, None]
            positions = jnp.stack((pos, pos, pos), axis=0)
            # Inactive outputs are frozen below. Give their forward-only
            # cache cursors the common clock, avoiding a ragged-cache scatter
            # solely because another original group finished earlier. Active
            # cursors are untouched; genuine ragged active rows still fall back.
            active_rows = jnp.tile(active, state.rows_per_group)
            def forward_cursor(path, value):
                if (path and getattr(path[-1], 'key', None) == 'end_index'
                        and value.shape == (count,)
                        and jnp.issubdtype(value.dtype, jnp.integer)):
                    return jnp.where(active_rows, value, clock.astype(value.dtype))
                return value
            forward_cache = jax.tree.map_with_path(forward_cursor, rows['cache'])
            logits, cache = model_forward(params, last_tokens, positions,
                                          forward_cache, rows['token_valid_mask'])
            group_logits = packed_to_group_major(logits, groups)

            def sample(logits_for_group, key):
                return sample_token(logits_for_group, static.sampling_mode,
                                    static.temperature, static.top_p, static.top_k,
                                    static.forbidden_token_ids, key, step=clock)

            tokens_by_group, keys = jax.vmap(sample)(group_logits, state.keys)
            tokens = group_major_to_packed(tokens_by_group)
            done = rows['done'] | jnp.any(tokens[:, None] == eos_ids[None, :], axis=-1)
            updated = dict(rows, token_buffer=rows['token_buffer'].at[:, clock + 1].set(tokens),
                           token_valid_mask=rows['token_valid_mask'].at[:, clock + 1].set(True),
                           next_position=rows['next_position'] + 1, cache=cache, done=done)
            if rows['logits_buffer'] is not None:
                raise ValueError('Grouped decode does not retain full vocabulary logits')
            if rows['sampled_logprobs_buffer'] is not None:
                # Keep original per-token raw model logps (before sampling transforms).
                raw_logps = jax.nn.log_softmax(logits[:, 0, :].astype(jnp.float32), axis=-1)
                sampled = jnp.take_along_axis(raw_logps, tokens[:, None], axis=-1)[:, 0]
                updated['sampled_logprobs_buffer'] = rows['sampled_logprobs_buffer'].at[:, clock + 1].set(sampled)
            # Freeze a group's history only after all its rows are done,
            # as in independent eight-row while loops. Individual finished rows
            # continue advancing while another row in their group remains active.
            if retain_finished_cache:
                updated = jax.lax.cond(jnp.all(active), lambda _: updated,
                                       lambda _: select_active_rows(active, updated, rows),
                                       operand=None)
            else:
                # Model rows are independent. The output-only runner discards
                # final KV, so avoid a full-cache select on every remaining
                # token after one group stops. Keep KV outside the conditional
                # entirely; small observable histories retain strict freezing.
                proposed_outputs = {name: value for name, value in updated.items()
                                    if name != 'cache'}
                previous_outputs = {name: value for name, value in rows.items()
                                    if name != 'cache'}
                kept = jax.lax.cond(jnp.all(active), lambda _: proposed_outputs,
                                    lambda _: select_active_rows(active, proposed_outputs,
                                                                  previous_outputs),
                                    operand=None)
                updated = dict(kept, cache=cache)
            return state.replace(rows=updated,
                                 keys=jnp.where(active[:, None], keys, state.keys),
                                 group_steps=jnp.where(active, clock + 1, state.group_steps),
                                 decoding_step=clock + 1)

        return jax.lax.while_loop(condition, step, grouped)

    return jax.jit(decode)


def for_sampler(sampler):
    """Bind the output-only runner; completed groups' final KV is unspecified.

    GroupedSamplerRunner discards KV before finalizing original sampler outputs.
    Use the factory's strict default for callers that consume full cache states.
    """
    from flax import nnx

    def forward(params, last_tokens, positions, cache, valid_mask):
        model = nnx.merge(sampler._model_graphdef, params)
        return model(last_tokens, positions, None, None, cache, valid_mask)

    return make_grouped_decode(forward, sampler._sample_token,
                               retain_finished_cache=False)
