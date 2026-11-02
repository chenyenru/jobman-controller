"""Unintegrated prefill-eight / grouped-decode sampler experiment.

Use this runner only in an explicitly gated experiment in the same restored
logical run. It does not install itself, change a recipe, or enable promotion.
"""
import time
import jax
import numpy as np

from grouped_decode import for_sampler
from grouped_state import pack_sampling_states, unpack_rows
from sampler_phases import prepare, finalize


def _ready(tree):
    for leaf in jax.tree.leaves(tree):
        block = getattr(leaf, 'block_until_ready', None)
        if block is not None:
            block()


class GroupedSamplerRunner:
    def __init__(self, sampler):
        self.sampler = sampler
        self.decode = for_sampler(sampler)

    def generate_groups(self, requests):
        """Return original sampler outputs in original group order plus timings.

        Each request uses generate_with_tokens keyword arguments for exactly
        eight original rows, including that group's original scalar seed and
        vision padding target. The model's flattened parameter object must stay
        unchanged for the entire call. A caller must preserve the runtime's
        original eight-row chunk boundaries and restore its padding settings.
        """
        if len(requests) not in (1, 2, 4, 8):
            raise ValueError('Expected one, two, four or eight original groups')
        for request in requests:
            prompts = request.get('prompts')
            if isinstance(prompts, str) or prompts is None or len(prompts) != 8:
                raise ValueError('Every original prefill group must contain eight rows')
            if request.get('row_seeds') is not None:
                raise ValueError('Production comparison requires original scalar group seeds')
            if type(request.get('seed')) is not int:
                raise ValueError('An explicit original scalar group seed is required')
            if not request.get('return_logprobs'):
                raise ValueError('Grouped production comparisons require sampled logprobs')
        began = time.perf_counter()
        params = self.sampler._flattened_model_state
        prepared = []
        prefill_times = []
        for request in requests:
            tick = time.perf_counter()
            value = prepare(self.sampler, **dict(request))
            _ready(value.state)
            prefill_times.append(time.perf_counter() - tick)
            if prepared and not np.array_equal(np.asarray(value.eos_ids), np.asarray(prepared[0].eos_ids)):
                raise ValueError('EOS IDs must match across combined groups')
            prepared.append(value)
        if self.sampler._flattened_model_state is not params:
            raise RuntimeError('Rollout parameter object changed during prefill')
        tick = time.perf_counter()
        states = [value.state for value in prepared]
        packed = pack_sampling_states(states)
        _ready(packed)
        packing_seconds = time.perf_counter() - tick
        # Finalization never reads KV. Retain only lightweight reconstruction
        # templates and prompt/EOS metadata once packing has completed.
        templates = [state.replace(cache=None) for state in states]
        prompts = [item.prompt_tokens for item in prepared]
        eos_ids = prepared[0].eos_ids
        del states, prepared, value
        tick = time.perf_counter()
        decoded = self.decode(params, packed, eos_ids)
        _ready(decoded)
        decode_seconds = time.perf_counter() - tick
        del packed
        tick = time.perf_counter()
        output_fields = {name: decoded.rows[name] for name in
                         ('token_buffer', 'token_valid_mask', 'sampled_logprobs_buffer')}
        output_rows = unpack_rows(output_fields, len(requests))
        keys, clocks = decoded.keys, decoded.group_steps
        _ready(output_rows)
        del decoded
        outputs = [finalize(self.sampler,
                            template.replace(**row, seed=keys[index], decoding_step=clocks[index]),
                            prompt, eos_ids)
                   for index, (template, row, prompt) in enumerate(zip(templates, output_rows, prompts))]
        if self.sampler._flattened_model_state is not params:
            raise RuntimeError('Rollout parameter object changed during grouped decode')
        timings = {'groups': len(requests), 'prefill_batch_size': 8,
                   'decode_batch_size': 8 * len(requests),
                   'prefill_seconds': prefill_times, 'packing_seconds': packing_seconds,
                   'decode_seconds': decode_seconds,
                   'finalize_seconds': time.perf_counter() - tick,
                   'total_seconds': time.perf_counter() - began}
        return outputs, timings
