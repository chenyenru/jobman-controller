"""Bounded host-only rollout diagnostics; never an acceptance/promotion gate.

Inputs are already materialized NumPy/ordinary-Python rollout outputs. This
module imports no JAX, changes no state, performs no I/O, and never emits prompt
tokens or text. Completion token windows are bounded. Fingerprints cover all
recognized fields, including hashed text/prompt tokens and optional full buffers.
Invoke outside timed generation; keep the existing acceptance comparator intact.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping

import numpy as np

SCHEMA = 1
MAX_CHUNKS = 64
MAX_ROWS = 128
MAX_TOKENS = 16384
MAX_ISSUES = 32
MAX_REPEATS = 8
_ALIASES = {
    'tokens': ('completion_tokens', 'tokens'),
    'prompts': ('prompt_tokens', 'left_padded_prompt_tokens'),
    'terminated': ('completion_terminated', 'terminated'),
    'texts': ('texts', 'text'),
    'logprobs': ('completion_logprobs', 'logprobs'),
    'prompt_seq_len': ('prompt_seq_len',),
    'token_buffer': ('token_buffer',),
    'token_valid_mask': ('token_valid_mask',),
}


def _get(output, field):
    for name in _ALIASES[field]:
        value = output.get(name) if isinstance(output, Mapping) else getattr(output, name, None)
        if value is not None:
            return value
    return None


def _plain(value, depth=0):
    if depth > 3:
        return False
    if isinstance(value, (list, tuple)):
        return len(value) <= MAX_TOKENS and all(_plain(item, depth + 1) for item in value)
    return isinstance(value, (int, float, bool, np.integer, np.floating, np.bool_))


def _array(value, *, kinds, ndim):
    # Deliberately do not call np.asarray on device arrays or arbitrary objects.
    if isinstance(value, np.ndarray):
        array = value
    elif isinstance(value, (list, tuple)) and _plain(value):
        try:
            empty_dtype = np.int64 if 'i' in kinds else (np.bool_ if kinds == 'b' else np.float64)
            array = np.asarray(value, dtype=empty_dtype) if not value else np.asarray(value)
        except (ValueError, TypeError):
            return None
    else:
        return None
    if array.ndim != ndim or array.dtype.kind not in kinds:
        return None
    if array.size > MAX_ROWS * MAX_TOKENS or any(n > MAX_TOKENS for n in array.shape):
        return None
    return array


def _rows(value):
    if isinstance(value, np.ndarray) and value.ndim >= 1:
        return value if len(value) <= MAX_ROWS else None
    if isinstance(value, (list, tuple)) and len(value) <= MAX_ROWS:
        return value
    return None


def _array_digest(array):
    if array is None:
        return None
    # Canonical byte order/layout make the fingerprint independent of strides.
    dtype = array.dtype.newbyteorder('<')
    canonical = np.ascontiguousarray(array, dtype=dtype)
    h = hashlib.sha256()
    h.update(json.dumps([dtype.str, list(array.shape)], separators=(',', ':')).encode())
    h.update(canonical.tobytes())
    return h.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _normalize(outputs):
    if not isinstance(outputs, (list, tuple)) or len(outputs) > MAX_CHUNKS:
        raise ValueError('Expected a bounded list/tuple of host rollout chunks')
    normalized, issues = [], []
    issue_count = 0

    def issue(chunk, field, code, row=None):
        nonlocal issue_count
        issue_count += 1
        if len(issues) < MAX_ISSUES:
            item = {'chunk': chunk, 'field': field, 'code': code}
            if row is not None:
                item['row'] = row
            issues.append(item)

    for index, output in enumerate(outputs):
        current = {'rows': [], 'prompt_seq_len': None}
        width = _get(output, 'prompt_seq_len')
        if (isinstance(width, (int, np.integer)) and not isinstance(width, (bool, np.bool_))
                and 0 <= width <= MAX_TOKENS):
            current['prompt_seq_len'] = int(width)
        else:
            issue(index, 'prompt_seq_len', 'invalid_integer')
        fields = {name: _rows(_get(output, name))
                  for name in ('tokens', 'prompts', 'terminated', 'texts', 'logprobs')}
        token_rows = fields['tokens']
        count = len(token_rows) if token_rows is not None else 0
        current['row_count'] = count if token_rows is not None else None
        for name, rows in fields.items():
            if rows is None:
                issue(index, name, 'missing_or_invalid_rows')
            elif len(rows) != count:
                issue(index, name, 'row_count_mismatch')
        for row in range(count):
            item = {}
            for name, kinds in (('tokens', 'iu'), ('prompts', 'iu'), ('logprobs', 'f')):
                values = fields[name]
                item[name] = (_array(values[row], kinds=kinds, ndim=1)
                              if values is not None and row < len(values) else None)
                if item[name] is None:
                    issue(index, name, 'invalid_row_shape_dtype_or_non_host', row)
            tokens, prompts, logps = item['tokens'], item['prompts'], item['logprobs']
            if prompts is not None and current['prompt_seq_len'] != len(prompts):
                issue(index, 'prompts', 'prompt_width_mismatch', row)
            if tokens is not None and np.any(tokens < 0):
                issue(index, 'tokens', 'negative_token_id', row)
            if logps is not None:
                if tokens is not None and logps.shape != tokens.shape:
                    issue(index, 'logprobs', 'token_alignment_mismatch', row)
                if not np.isfinite(logps).all():
                    issue(index, 'logprobs', 'nonfinite', row)
            for name, allowed in (('texts', (str,)), ('terminated', (bool, np.bool_))):
                values = fields[name]
                value = values[row] if values is not None and row < len(values) else None
                item[name] = value if isinstance(value, allowed) else None
                if item[name] is None:
                    issue(index, name, 'invalid_row_type', row)
            current['rows'].append(item)
        for name, kinds in (('token_buffer', 'iu'), ('token_valid_mask', 'b')):
            value = _get(output, name)
            array = None if value is None else _array(value, kinds=kinds, ndim=2)
            current[name] = array
            if value is not None and (array is None or array.shape[0] != count):
                issue(index, name, 'invalid_buffer_shape_dtype_or_non_host')
            if array is not None and name == 'token_buffer' and array.shape[0] == count:
                for row, item in enumerate(current['rows']):
                    width = current['prompt_seq_len']
                    if width is not None and item['prompts'] is not None:
                        if not np.array_equal(array[row, :width], item['prompts']):
                            issue(index, name, 'prompt_buffer_alignment_mismatch', row)
                    if width is not None and item['tokens'] is not None:
                        length = len(item['tokens'])
                        if not np.array_equal(array[row, width:width + length], item['tokens']):
                            issue(index, name, 'completion_buffer_alignment_mismatch', row)
        normalized.append(current)

    def fingerprint_chunk(chunk):
        rows = []
        for row in chunk['rows']:
            rows.append({**{key: _array_digest(row[key]) for key in ('tokens', 'prompts', 'logprobs')},
                         'texts': (hashlib.sha256(row['texts'].encode()).hexdigest()
                                   if row['texts'] is not None else None),
                         'terminated': bool(row['terminated']) if row['terminated'] is not None else None})
        return {'rows': rows, 'row_count': chunk['row_count'],
                'prompt_seq_len': chunk['prompt_seq_len'],
                **{key: _array_digest(chunk[key]) for key in ('token_buffer', 'token_valid_mask')}}

    fingerprints = [_digest(fingerprint_chunk(chunk)) for chunk in normalized]
    valid = issue_count == 0
    return normalized, {'valid_host_output': valid, 'issue_count': issue_count,
                        'issues': issues, 'issues_truncated': issue_count > len(issues),
                        'chunk_count': len(normalized),
                        'completion_rows': sum(len(chunk['rows']) for chunk in normalized),
                        'generated_tokens': sum(len(row['tokens']) for chunk in normalized
                                                for row in chunk['rows'] if row['tokens'] is not None),
                        'generated_tokens_complete': all(row['tokens'] is not None
                                                        for chunk in normalized for row in chunk['rows'])
                        and all(chunk['row_count'] is not None for chunk in normalized),
                        'output_sha256': _digest(fingerprints) if valid else None,
                        'chunk_sha256': fingerprints if valid else None}


def _first_array_difference(first, second):
    if first is None or second is None:
        return None
    shared = min(len(first), len(second))
    differing = np.flatnonzero(first[:shared] != second[:shared])
    return int(differing[0]) if differing.size else (shared if len(first) != len(second) else None)


def _window(tokens, position, radius):
    if tokens is None or position is None:
        return None
    start, end = max(0, position - radius), min(len(tokens), position + radius + 1)
    return {'start_completion_position': start, 'token_ids': [int(x) for x in tokens[start:end]]}


def compare_outputs(reference_chunks, candidate_chunks, *, chunk_indices=None,
                    logprob_atol=1e-6, token_radius=2, max_detail_rows=16):
    """Describe divergence without returning or changing an acceptance decision.

    Positions are zero-based completion positions. Absolute buffer positions are
    reported separately using each side's own prompt width. Common-prefix logps
    exclude the first differing token, and are meaningful as same-history
    evidence only when prompt tokens match. Text and prompt content is hashed.
    """
    if (isinstance(logprob_atol, bool) or not isinstance(logprob_atol, (int, float))
            or not math.isfinite(logprob_atol) or logprob_atol < 0):
        raise ValueError('logprob_atol must be finite and nonnegative')
    if type(token_radius) is not int or not 0 <= token_radius <= 4:
        raise ValueError('token_radius must be an integer from zero through four')
    if type(max_detail_rows) is not int or not 1 <= max_detail_rows <= 64:
        raise ValueError('max_detail_rows must be an integer from one through 64')
    reference, old_summary = _normalize(reference_chunks)
    candidate, new_summary = _normalize(candidate_chunks)
    maximum = max(len(reference), len(candidate))
    if chunk_indices is None:
        chunk_indices = list(range(maximum))
    if (not isinstance(chunk_indices, (list, tuple)) or len(chunk_indices) != maximum
            or any(type(value) is not int or value < 0 for value in chunk_indices)
            or len(set(chunk_indices)) != len(chunk_indices)):
        raise ValueError('chunk_indices must be unique nonnegative integers covering all chunks')
    result = {'schema': SCHEMA, 'diagnostic_only': True,
              'reference': old_summary, 'candidate': new_summary,
              'logprob_atol_for_diagnostics': float(logprob_atol),
              'first_difference': None, 'first_token_difference': None,
              'first_logprob_difference': None, 'rows': [], 'row_details_truncated': False,
              'compared_rows': 0, 'common_prefix_logprob_count': 0,
              'common_prefix_nonfinite_count': 0, 'common_prefix_max_abs_logprob_error': None,
              'optional_buffers': {}}

    def location(index, row=None):
        item = {'chunk': index, 'original_chunk_index': chunk_indices[index]}
        if row is not None:
            item['row'] = row
        return item

    def first(item):
        if result['first_difference'] is None:
            result['first_difference'] = item

    if len(reference) != len(candidate):
        first({'field': 'chunk_count', 'reference': len(reference), 'candidate': len(candidate)})
    for side, summary in (('reference', old_summary), ('candidate', new_summary)):
        if summary['issues']:
            issue = summary['issues'][0]
            first({**location(issue['chunk'], issue.get('row')), 'side': side,
                   'field': issue['field'], 'code': issue['code']})
    prefix_worst = None
    for chunk, (old, new) in enumerate(zip(reference, candidate)):
        if old['row_count'] != new['row_count']:
            first({**location(chunk), 'field': 'row_count',
                   'reference': old['row_count'], 'candidate': new['row_count']})
        if old['prompt_seq_len'] != new['prompt_seq_len']:
            first({**location(chunk), 'field': 'prompt_seq_len',
                   'reference': old['prompt_seq_len'], 'candidate': new['prompt_seq_len']})
        for row_index, (a, b) in enumerate(zip(old['rows'], new['rows'])):
            result['compared_rows'] += 1
            place = location(chunk, row_index)
            tokens_a, tokens_b = a['tokens'], b['tokens']
            position = _first_array_difference(tokens_a, tokens_b)
            prefix = (position if position is not None else min(len(tokens_a), len(tokens_b))
                      ) if tokens_a is not None and tokens_b is not None else 0
            prompts_match = (a['prompts'] is not None and b['prompts'] is not None
                             and np.array_equal(a['prompts'], b['prompts'])
                             and old['prompt_seq_len'] == new['prompt_seq_len'])
            info = {**place, 'reference_length': len(tokens_a) if tokens_a is not None else None,
                    'candidate_length': len(tokens_b) if tokens_b is not None else None,
                    'reference_terminated': bool(a['terminated']) if a['terminated'] is not None else None,
                    'candidate_terminated': bool(b['terminated']) if b['terminated'] is not None else None,
                    'common_token_prefix_length': prefix, 'prompt_identity_matches': bool(prompts_match),
                    'common_prefix_logprob_count': 0, 'common_prefix_max_abs_logprob_error': None,
                    'common_prefix_nonfinite_count': 0}
            if not prompts_match:
                first({**place, 'field': 'prompt_identity'})
            if position is not None:
                token_diff = {**place, 'field': 'completion_tokens', 'completion_position': position,
                              **{name: info[name] for name in (
                                  'reference_length', 'candidate_length',
                                  'reference_terminated', 'candidate_terminated')},
                              'reference_buffer_position': (old['prompt_seq_len'] + position
                                                            if old['prompt_seq_len'] is not None else None),
                              'candidate_buffer_position': (new['prompt_seq_len'] + position
                                                            if new['prompt_seq_len'] is not None else None),
                              'reference_window': _window(tokens_a, position, token_radius),
                              'candidate_window': _window(tokens_b, position, token_radius)}
                if result['first_token_difference'] is None:
                    result['first_token_difference'] = token_diff
                first(token_diff)
                info['first_token_difference'] = token_diff
            if a['terminated'] != b['terminated']:
                first({**place, 'field': 'terminated'})
            if a['texts'] != b['texts']:
                first({**place, 'field': 'texts'})
            logps_a, logps_b = a['logprobs'], b['logprobs']
            if logps_a is not None and logps_b is not None:
                count = min(prefix, len(logps_a), len(logps_b)) if prompts_match else 0
                left, right = logps_a[:count].astype(np.float64), logps_b[:count].astype(np.float64)
                finite = np.isfinite(left) & np.isfinite(right)
                invalid = int(np.count_nonzero(~finite))
                errors = np.abs(left[finite] - right[finite])
                worst = float(errors.max()) if errors.size else None
                info.update(common_prefix_logprob_count=count,
                            common_prefix_nonfinite_count=invalid,
                            common_prefix_max_abs_logprob_error=worst)
                result['common_prefix_logprob_count'] += count
                result['common_prefix_nonfinite_count'] += invalid
                if worst is not None:
                    prefix_worst = max(prefix_worst or 0.0, worst)
                with np.errstate(invalid='ignore'):
                    mismatch = np.flatnonzero(~finite | (np.abs(left - right) > logprob_atol))
                if mismatch.size:
                    logp_diff = {**place, 'field': 'common_prefix_logprobs',
                                 'completion_position': int(mismatch[0]),
                                 'nonfinite': bool(not finite[mismatch[0]])}
                    if result['first_logprob_difference'] is None:
                        result['first_logprob_difference'] = logp_diff
                    first(logp_diff)
            if len(result['rows']) < max_detail_rows:
                result['rows'].append(info)
        for field in ('token_buffer', 'token_valid_mask'):
            a, b = old[field], new[field]
            equal = a is not None and b is not None and np.array_equal(a, b)
            entry = {'chunk': chunk, 'original_chunk_index': chunk_indices[chunk],
                     'reference_available': a is not None, 'candidate_available': b is not None,
                     'equal': bool(equal) if a is not None and b is not None else None}
            result['optional_buffers'].setdefault(field, []).append(entry)
            if (a is None) != (b is None) or (a is not None and not equal):
                first({**location(chunk), 'field': field})
    result['common_prefix_max_abs_logprob_error'] = prefix_worst
    result['row_details_truncated'] = result['compared_rows'] > len(result['rows'])
    result['exact_output_fingerprint_matches'] = bool(
        old_summary['valid_host_output'] and new_summary['valid_host_output']
        and old_summary['output_sha256'] == new_summary['output_sha256'])
    return result


def diagnose_repetitions(reference_chunks, candidate_repetitions, **options):
    """Compare each repeat to baseline, then to candidate repeat zero exactly.

    Exact self-repeat equivalence includes all recognized fields/dtypes and
    requires valid finite logprobs. A matching hash never waives invalid output.
    This is deliberately separate from the production gate's tolerance policy.
    """
    if (not isinstance(candidate_repetitions, (list, tuple))
            or not 1 <= len(candidate_repetitions) <= MAX_REPEATS):
        raise ValueError('Expected from one through eight candidate repetitions')
    comparisons = [compare_outputs(reference_chunks, item, **options)
                   for item in candidate_repetitions]
    first = candidate_repetitions[0]
    self_comparisons = []
    for item in candidate_repetitions:
        self_options = dict(options, logprob_atol=0.0)
        if self_options.get('chunk_indices') is not None:
            self_options['chunk_indices'] = self_options['chunk_indices'][:max(len(first), len(item))]
        self_comparisons.append(compare_outputs(first, item, **self_options))
    return {'schema': SCHEMA, 'diagnostic_only': True,
            'reference_comparisons': comparisons,
            'candidate_self_repeat': {
                'reference_repetition': 0,
                'all_exact': all(item['exact_output_fingerprint_matches'] for item in self_comparisons),
                'output_sha256': [item['candidate']['output_sha256'] for item in comparisons],
                'comparisons': self_comparisons}}
