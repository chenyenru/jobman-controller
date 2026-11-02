"""Bounded NumPy-only actor/rollout logprob diagnostics; no acceptance decision.

Inputs are the trainer's aligned [B,L-1] logps and original [B,L] completion
mask. No JAX, model execution, optimizer mutation, file I/O, or network activity.
"""
from __future__ import annotations

import math
import numpy as np

MAX_ROWS = 64
MAX_WIDTH = 4096


def _array_logps(value, name):
    result = np.asarray(value)
    if result.ndim != 2 or not np.issubdtype(result.dtype, np.floating):
        raise ValueError(name + ' must be a rank-two floating-point array')
    return result


def _scalar(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _mean(values):
    scale = np.max(np.abs(values))
    return 0.0 if scale == 0 else float(np.mean(values / scale) * scale)


def _stats(delta, actor, behavior, *, low, high, signs=None):
    if not delta.size:
        return {'count': 0, 'delta_mean': None, 'delta_abs_max': None,
                'delta_abs_p99': None, 'delta_rms': None,
                'mean_behavior_minus_actor': None,
                'actor_logp_mean': None, 'behavior_logp_mean': None,
                'ratio_below_clip_fraction': None, 'ratio_above_clip_fraction': None,
                'ratio_outside_clip_fraction': None,
                'policy_clip_fraction_from_advantage_sign': None,
                'production_clamped_ratio_mean': None,
                'raw_ratio_min': None, 'raw_ratio_max': None,
                'raw_ratio_overflow_count': 0, 'raw_ratio_underflow_count': 0}
    below, above = delta < math.log(low), delta > math.log(high)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        raw_ratio = np.exp(delta)
        # Scaling avoids intermediate square overflow on very large finite tails.
        absolute = np.abs(delta)
        scale = np.max(absolute)
        rms = 0.0 if scale == 0 else float(scale * np.sqrt(np.mean((delta / scale) ** 2)))
    return {
        'count': int(delta.size),
        'delta_mean': _scalar(_mean(delta)),
        'delta_abs_max': _scalar(np.max(absolute)),
        'delta_abs_p99': _scalar(np.percentile(absolute, 99)),
        'delta_rms': _scalar(rms),
        'mean_behavior_minus_actor': _scalar(-_mean(delta)),
        'actor_logp_mean': _scalar(_mean(actor)),
        'behavior_logp_mean': _scalar(_mean(behavior)),
        'ratio_below_clip_fraction': float(np.mean(below)),
        'ratio_above_clip_fraction': float(np.mean(above)),
        'ratio_outside_clip_fraction': float(np.mean(below | above)),
        'policy_clip_fraction_from_advantage_sign': (None if signs is None else
            float(np.mean(((signs > 0) & above) | ((signs < 0) & below)))),
        'production_clamped_ratio_mean': float(np.mean(np.exp(np.clip(delta, -20, 20)))),
        'raw_ratio_min': _scalar(np.min(raw_ratio)),
        'raw_ratio_max': _scalar(np.max(raw_ratio)),
        'raw_ratio_overflow_count': int(np.count_nonzero(np.isinf(raw_ratio))),
        'raw_ratio_underflow_count': int(np.count_nonzero(raw_ratio == 0)),
    }


def summarize_actor_behavior(actor_logps, behavior_logps, completion_mask, *,
        input_tokens=None, completion_tokens=None, completion_logps=None,
        eos_ids=(), advantages=None, clip_epsilon_low=0.2, clip_epsilon_high=0.2,
        max_details=12):
    """Report unchanged-weight actor minus sampled raw-policy logps.

    Optional original completion rows independently verify token/logp alignment;
    use them in actual-model probes to catch missing or shifted rows. EOS tokens
    remain included in the retained completion mask. Finite-only statistics are
    explicitly counted; invalid active tokens set status='nonfinite', never a pass.
    A zero-token mask returns status='no_completion_tokens'. No tolerance or gate
    is applied. Ratios and clipping fractions describe tokenwise PPO arithmetic,
    not an accuracy or convergence guarantee.
    """
    actor_original = _array_logps(actor_logps, 'actor_logps')
    behavior_original = _array_logps(behavior_logps, 'behavior_logps')
    if actor_original.shape != behavior_original.shape:
        raise ValueError('Actor and behavior logps must have exactly equal shapes')
    rows, columns = actor_original.shape
    if not 0 < rows <= MAX_ROWS or not 0 < columns <= MAX_WIDTH:
        raise ValueError('Aligned arrays exceed the bounded diagnostic shape')
    mask = np.asarray(completion_mask)
    if mask.dtype != np.bool_ or mask.shape != (rows, columns + 1):
        raise ValueError('Use the original boolean [B,L] completion mask, not a shifted mask')
    if np.any(mask[:, 0]):
        raise ValueError('Position zero cannot have a causal completion logprob')
    if (isinstance(clip_epsilon_low, bool) or isinstance(clip_epsilon_high, bool)
            or not math.isfinite(clip_epsilon_low) or not math.isfinite(clip_epsilon_high)
            or not 0 <= clip_epsilon_low < 1 or clip_epsilon_high < 0):
        raise ValueError('Invalid PPO clipping bounds')
    if type(max_details) is not int or not 0 <= max_details <= 64:
        raise ValueError('max_details must be an integer from zero through64')
    valid = mask[:, 1:]
    for row in range(rows):
        positions = np.flatnonzero(valid[row])
        if positions.size and positions[-1] - positions[0] + 1 != positions.size:
            raise ValueError('A retained completion must be one contiguous token interval')
    tokens = None if input_tokens is None else np.asarray(input_tokens)
    if tokens is not None and (tokens.shape != mask.shape or not np.issubdtype(tokens.dtype, np.integer)):
        raise ValueError('input_tokens must have the exact integer [B,L] trajectory shape')
    if completion_tokens is not None and tokens is None:
        raise ValueError('Original completion token rows require input_tokens')
    eos = tuple(eos_ids)
    if eos and tokens is None:
        raise ValueError('EOS diagnostics require input_tokens')
    if any(not isinstance(token, (int, np.integer)) or isinstance(token, (bool, np.bool_)) for token in eos):
        raise ValueError('EOS IDs must be integers')
    for values, name in ((completion_tokens, 'completion_tokens'), (completion_logps, 'completion_logps')):
        if values is not None and len(values) != rows:
            raise ValueError(name + ' row count must match the full trajectory')
        if values is None:
            continue
        for row, supplied in enumerate(values):
            supplied = np.asarray(supplied)
            if supplied.ndim != 1 or supplied.size != np.count_nonzero(valid[row]):
                raise ValueError(name + ' must match every retained completion-mask position')
            if name == 'completion_tokens':
                if supplied.size and not np.issubdtype(supplied.dtype, np.integer):
                    raise ValueError('Completion token IDs must be integers')
                expected = tokens[row, 1:][valid[row]]
            else:
                if supplied.size and not np.issubdtype(supplied.dtype, np.floating):
                    raise ValueError('Completion logprobs must be floating point')
                expected = behavior_original[row, valid[row]]
            if not np.array_equal(supplied, expected, equal_nan=True):
                raise ValueError(name + ' does not align with the supplied trajectory')
    signs = None
    if advantages is not None:
        advantages = np.asarray(advantages, dtype=np.float64)
        if advantages.shape != (rows,) or not np.isfinite(advantages).all():
            raise ValueError('Advantages must be one finite scalar per completion row')
        signs = np.broadcast_to(advantages[:, None], valid.shape)
    actor = actor_original.astype(np.float64)
    behavior = behavior_original.astype(np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        delta = actor - behavior
    finite = np.isfinite(actor) & np.isfinite(behavior) & np.isfinite(delta)
    good = valid & finite
    invalid = valid & ~finite
    low, high = 1 - clip_epsilon_low, 1 + clip_epsilon_high
    total = int(np.count_nonzero(valid))
    bad = int(np.count_nonzero(invalid))
    result = {
        'schema': 1, 'report_only': True, 'promotion_performed': False,
        'status': 'no_completion_tokens' if not total else 'nonfinite' if bad else 'finite',
        'aligned_shape': [rows, columns], 'mask_coordinates': 'unshifted [B,L]; logp column j predicts token j+1',
        'actor_dtype': str(actor_original.dtype), 'behavior_dtype': str(behavior_original.dtype),
        'completion_token_count': total, 'finite_completion_token_count': int(np.count_nonzero(good)),
        'nonfinite_completion_token_count': bad,
        'nonfinite_ignored_token_count': int(np.count_nonzero(~valid & ~finite)),
        'actor_nonfinite_completion_count': int(np.count_nonzero(valid & ~np.isfinite(actor))),
        'behavior_nonfinite_completion_count': int(np.count_nonzero(valid & ~np.isfinite(behavior))),
        'actor_positive_logp_count': int(np.count_nonzero(good & (actor > 0))),
        'behavior_positive_logp_count': int(np.count_nonzero(good & (behavior > 0))),
        'clip_ratio_bounds': [low, high],
        'input_tokens_supplied': tokens is not None,
        'original_completion_tokens_checked': completion_tokens is not None,
        'original_completion_logps_checked': completion_logps is not None,
        'finite_token_statistics': _stats(delta[good], actor[good], behavior[good], low=low, high=high,
            signs=None if signs is None else signs[good]),
        'rows': [], 'details': [],
    }
    for row in range(rows):
        row_good = good[row]
        positions = np.flatnonzero(valid[row]) + 1
        eos_positions = [] if tokens is None or not eos else [int(position) for position in positions
            if int(tokens[row, position]) in eos]
        result['rows'].append({
            'row': row, 'completion_token_count': int(positions.size),
            'first_target_position': int(positions[0]) if positions.size else None,
            'last_target_position': int(positions[-1]) if positions.size else None,
            'nonfinite_completion_token_count': int(np.count_nonzero(invalid[row])),
            'retained_eos_count': len(eos_positions),
            'retained_eos_positions': eos_positions[:min(max_details, 8)],
            'eos_followed_by_retained_tokens': bool(eos_positions and eos_positions[0] != positions[-1]),
            'finite_token_statistics': _stats(delta[row, row_good], actor[row, row_good], behavior[row, row_good],
                low=low, high=high, signs=None if signs is None else signs[row, row_good]),
        })
    bad_indices = np.flatnonzero(invalid)
    good_indices = np.flatnonzero(good)
    order = good_indices[np.argsort(-np.abs(delta.reshape(-1)[good_indices]), kind='stable')]
    selected = np.concatenate((bad_indices[:max_details], order[:max_details]))[:max_details]
    for index in selected:
        row, column = np.unravel_index(int(index), valid.shape)
        target = int(column + 1)
        result['details'].append({
            'row': int(row), 'target_position': target,
            'completion_index': int(np.count_nonzero(valid[row, :column])),
            'token_id': None if tokens is None else int(tokens[row, target]),
            'actor_logp': _scalar(actor[row, column]), 'behavior_logp': _scalar(behavior[row, column]),
            'delta': _scalar(delta[row, column]), 'finite': bool(finite[row, column]),
        })
    return result
