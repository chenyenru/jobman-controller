"""Local host fixtures only; no numerical performance or TPU claims."""
import copy
import json
from types import SimpleNamespace
import unittest

import numpy as np

from rollout_diagnostics import compare_outputs, diagnose_repetitions


def output(tokens=((10, 11, 12), (20, 21)), *, width=4, terminated=(True, False)):
    prompts = np.arange(len(tokens) * width, dtype=np.int32).reshape(len(tokens), width)
    return {'completion_tokens': [np.array(row, np.int32) for row in tokens],
            'completion_logprobs': [np.full(len(row), -0.5, np.float32) for row in tokens],
            'prompt_tokens': prompts, 'prompt_seq_len': width,
            'completion_terminated': list(terminated),
            'texts': ['PRIVATE_GENERATED_TEXT_' + str(row) for row in range(len(tokens))]}


def as_rollout(value):
    return SimpleNamespace(tokens=value['completion_tokens'],
                           logprobs=value['completion_logprobs'],
                           left_padded_prompt_tokens=value['prompt_tokens'],
                           prompt_seq_len=value['prompt_seq_len'],
                           terminated=value['completion_terminated'], text=value['texts'])


class DiagnosticsTest(unittest.TestCase):
    def test_exact_alias_interfaces_fingerprints_and_no_raw_text(self):
        original = output()
        result = compare_outputs([as_rollout(original)], [copy.deepcopy(original)])
        self.assertTrue(result['exact_output_fingerprint_matches'])
        self.assertIsNone(result['first_difference'])
        self.assertEqual(result['candidate']['generated_tokens'], 5)
        self.assertEqual(result['common_prefix_logprob_count'], 5)
        self.assertEqual(result['common_prefix_max_abs_logprob_error'], 0)
        serialized = json.dumps(result, allow_nan=False)
        self.assertNotIn('PRIVATE_GENERATED_TEXT', serialized)
        self.assertNotIn('prompt_tokens', serialized)
        self.assertNotIn('passed', result)

    def test_first_chunk_row_and_token_with_bounded_window(self):
        original = [output(), output(), output()]
        candidate = copy.deepcopy(original)
        candidate[1]['completion_tokens'][1][1] = 99
        candidate[2]['completion_tokens'][0][0] = 100
        result = compare_outputs(original, candidate, chunk_indices=[0, 160, 319], token_radius=1)
        first = result['first_token_difference']
        self.assertEqual((first['chunk'], first['original_chunk_index'], first['row'],
                          first['completion_position']), (1, 160, 1, 1))
        self.assertEqual(first['reference_buffer_position'], 5)
        self.assertEqual(first['candidate_window']['token_ids'], [20, 99])
        self.assertEqual(result['rows'][3]['common_token_prefix_length'], 1)

    def test_eos_length_mismatch_does_not_invent_missing_token(self):
        original = output()
        candidate = output(tokens=((10, 11), (20, 21)), terminated=(False, False))
        result = compare_outputs([original], [candidate], token_radius=0)
        first = result['first_token_difference']
        self.assertEqual(first['completion_position'], 2)
        self.assertEqual(first['reference_window']['token_ids'], [12])
        self.assertEqual(first['candidate_window']['token_ids'], [])
        self.assertEqual(result['reference']['generated_tokens'], 5)
        self.assertEqual(result['candidate']['generated_tokens'], 4)
        row = result['rows'][0]
        self.assertEqual((row['reference_length'], row['candidate_length']), (3, 2))
        self.assertTrue(row['reference_terminated'])
        self.assertFalse(row['candidate_terminated'])

    def test_common_prefix_error_excludes_different_token_and_suffix(self):
        original = output()
        candidate = copy.deepcopy(original)
        candidate['completion_tokens'][0][2] = 99
        candidate['completion_logprobs'][0][:] = [-0.5, -0.25, -100.0]
        result = compare_outputs([original], [candidate])
        self.assertEqual(result['common_prefix_max_abs_logprob_error'], 0.25)
        self.assertEqual(result['rows'][0]['common_prefix_logprob_count'], 2)
        self.assertEqual(result['first_logprob_difference']['completion_position'], 1)
        self.assertEqual(result['first_token_difference']['completion_position'], 2)

    def test_offset_prefix_uses_each_prompt_width_and_disables_history_claim(self):
        original = output(width=4)
        candidate = output(width=7)
        candidate['completion_tokens'][0][1] = 88
        result = compare_outputs([original], [candidate])
        first = result['first_token_difference']
        self.assertEqual(first['reference_buffer_position'], 5)
        self.assertEqual(first['candidate_buffer_position'], 8)
        self.assertFalse(result['rows'][0]['prompt_identity_matches'])
        self.assertEqual(result['common_prefix_logprob_count'], 0)
        self.assertIsNone(result['common_prefix_max_abs_logprob_error'])

    def test_nonfinite_prefix_invalid_even_when_nan_fingerprints_repeat(self):
        original = output()
        candidate = copy.deepcopy(original)
        candidate['completion_logprobs'][0][1] = np.nan
        candidate['completion_logprobs'][1][0] = np.inf
        result = diagnose_repetitions([original], [[candidate], [copy.deepcopy(candidate)]])
        diagnostic = result['reference_comparisons'][0]
        self.assertFalse(diagnostic['candidate']['valid_host_output'])
        self.assertEqual(diagnostic['common_prefix_nonfinite_count'], 2)
        self.assertTrue(diagnostic['first_logprob_difference']['nonfinite'])
        self.assertFalse(result['candidate_self_repeat']['all_exact'])
        self.assertIsNone(diagnostic['candidate']['output_sha256'])
        json.dumps(result, allow_nan=False)

    def test_ragged_row_shape_and_row_count_are_bounded_failures(self):
        original = output()
        candidate = copy.deepcopy(original)
        candidate['completion_tokens'][0] = np.array([[10, 11, 12]], np.int32)
        candidate['completion_logprobs'] = candidate['completion_logprobs'][:1]
        result = compare_outputs([original], [candidate])
        self.assertFalse(result['candidate']['valid_host_output'])
        self.assertFalse(result['candidate']['generated_tokens_complete'])
        self.assertIn('row_count_mismatch', [item['code'] for item in result['candidate']['issues']])
        self.assertIn('invalid_row_shape_dtype_or_non_host',
                      [item['code'] for item in result['candidate']['issues']])
        self.assertFalse(result['exact_output_fingerprint_matches'])
        json.dumps(result, allow_nan=False)

    def test_candidate_self_repeat_separate_from_baseline_and_strict_logps(self):
        original = output()
        candidate = copy.deepcopy(original)
        candidate['completion_tokens'][0][1] = 77
        result = diagnose_repetitions([original], [[candidate], [copy.deepcopy(candidate)]])
        self.assertTrue(result['candidate_self_repeat']['all_exact'])
        self.assertFalse(result['reference_comparisons'][0]['exact_output_fingerprint_matches'])
        modified = copy.deepcopy(candidate)
        modified['completion_logprobs'][0][0] = np.nextafter(np.float32(-0.5), np.float32(0))
        result = diagnose_repetitions([original], [[candidate], [modified]])
        self.assertFalse(result['candidate_self_repeat']['all_exact'])
        self.assertIsNotNone(result['candidate_self_repeat']['comparisons'][1]['first_logprob_difference'])

    def test_optional_full_buffers_hashed_without_exposing_prompt_or_suffix(self):
        original = output()
        original['token_buffer'] = np.zeros((2, 12), np.int32)
        original['token_buffer'][:, :4] = original['prompt_tokens']
        for row, tokens in enumerate(original['completion_tokens']):
            original['token_buffer'][row, 4:4 + len(tokens)] = tokens
        original['token_valid_mask'] = np.ones((2, 12), bool)
        candidate = copy.deepcopy(original)
        candidate['token_buffer'][1, 11] = 999999
        result = compare_outputs([original], [candidate])
        self.assertTrue(result['candidate']['valid_host_output'])
        self.assertEqual(result['first_difference']['field'], 'token_buffer')
        self.assertFalse(result['exact_output_fingerprint_matches'])
        self.assertNotIn('999999', json.dumps(result))

    def test_host_only_never_calls_device_array_conversion(self):
        class DeviceArray:
            def __array__(self, *args, **kwargs):
                raise AssertionError('Device transfer was attempted')
        original = output()
        candidate = copy.deepcopy(original)
        candidate['completion_tokens'][0] = DeviceArray()
        result = compare_outputs([original], [candidate])
        self.assertFalse(result['candidate']['valid_host_output'])

    def test_output_bounds_preserve_first_late_mismatch_and_total_counts(self):
        original = [output() for _ in range(10)]
        candidate = copy.deepcopy(original)
        candidate[-1]['completion_tokens'][-1][-1] = 9
        result = compare_outputs(original, candidate, max_detail_rows=2)
        self.assertEqual(len(result['rows']), 2)
        self.assertTrue(result['row_details_truncated'])
        self.assertEqual(result['candidate']['generated_tokens'], 50)
        self.assertEqual(result['first_token_difference']['chunk'], 9)
        self.assertEqual(result['first_token_difference']['candidate_length'], 2)
        self.assertFalse(result['first_token_difference']['candidate_terminated'])

    def test_repeat_with_missing_chunk_keeps_structural_baseline_diagnostic(self):
        original = [output(), output(), output()]
        repeated = [[output(), output()], [output(), output()]]
        result = diagnose_repetitions(original, repeated, chunk_indices=[0, 160, 319])
        self.assertEqual(result['reference_comparisons'][0]['first_difference']['field'], 'chunk_count')
        self.assertTrue(result['candidate_self_repeat']['all_exact'])

    def test_fingerprint_stable_strides_and_readonly_inputs_unchanged(self):
        original = output()
        candidate = copy.deepcopy(original)
        backing = np.repeat(candidate['completion_tokens'][0], 2)
        candidate['completion_tokens'][0] = backing[::2]
        for row in original['completion_tokens'] + original['completion_logprobs']:
            row.flags.writeable = False
        result = compare_outputs([original], [candidate])
        self.assertTrue(result['exact_output_fingerprint_matches'])
        np.testing.assert_array_equal(original['completion_tokens'][0], [10, 11, 12])

    def test_empty_completion_valid_and_no_phantom_logprob_evidence(self):
        original = output(tokens=((), (20,)), terminated=(True, False))
        result = compare_outputs([original], [copy.deepcopy(original)])
        self.assertTrue(result['exact_output_fingerprint_matches'])
        self.assertEqual(result['rows'][0]['common_token_prefix_length'], 0)
        self.assertIsNone(result['rows'][0]['common_prefix_max_abs_logprob_error'])

    def test_plain_python_empty_completion_is_a_valid_host_row(self):
        original = output(tokens=((), (20,)), terminated=(True, False))
        original['completion_tokens'][0] = []
        original['completion_logprobs'][0] = []
        result = compare_outputs([original], [copy.deepcopy(original)])
        self.assertTrue(result['candidate']['valid_host_output'])
        self.assertTrue(result['exact_output_fingerprint_matches'])

    def test_controls_reject_unbounded_windows_and_bad_chunk_identity(self):
        for options in ({'token_radius': 5}, {'max_detail_rows': 0},
                        {'logprob_atol': float('nan')}, {'chunk_indices': [0, 0]}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                compare_outputs([output()], [output()], **options)


if __name__ == '__main__':
    unittest.main()
