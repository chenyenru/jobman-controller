"""Staged report-only hook for the pinned full-length KV benchmark.

Does not change the acceptance comparator, selection threshold, timing scope,
parameters, seeds or production generation. Install only before a benchmark.
"""
import hashlib
from pathlib import Path

import rollout_diagnostics

EXPECTED_TUNING_SHA256 = '5c75cf5b553a5a5ef29b2b21f5b1cbff1105e2012667033e35e49614c0f10e53'
EXPECTED_DIAGNOSTICS_SHA256 = 'd3fbbf172a40b521f09c12d6e57fd419933aa6800aa2608be2694bc16a931d61'


def make_benchmark_wrapper(tuning, original):
    def benchmark(rollout, prompts, images, config, num_splits, step):
        original_compare = tuning._compare
        initial_repetitions = {}
        indices = sorted({0, num_splits // 2, num_splits - 1})

        def compare(reference, candidate):
            # Compute the unchanged acceptance result before diagnostics. Never
            # rewrite its passed/reason/error fields, even if reporting fails.
            result = dict(original_compare(reference, candidate))
            try:
                options = dict(chunk_indices=indices, logprob_atol=tuning.PARITY_ATOL,
                               token_radius=2, max_detail_rows=8)
                details = rollout_diagnostics.compare_outputs(reference, candidate, **options)
                variant = bool(tuning.kv_update.FAST_PATH)
                first = initial_repetitions.setdefault(variant, candidate)
                repeat = rollout_diagnostics.compare_outputs(first, candidate,
                    **dict(options, logprob_atol=0.0, max_detail_rows=1, token_radius=0))
                details['variant_self_repeat'] = {
                    'reference_repetition': 0,
                    'exact': repeat['exact_output_fingerprint_matches'],
                    'reference_sha256': repeat['reference']['output_sha256'],
                    'candidate_sha256': repeat['candidate']['output_sha256'],
                    'first_difference': repeat['first_difference'],
                }
                result['diagnostic'] = details
            except Exception as error:
                # This report-only hook is not an additional promotion gate.
                result['diagnostic'] = {'diagnostic_only': True,
                                        'error_type': type(error).__name__}
            return result

        tuning._compare = compare
        try:
            report = original(rollout, prompts, images, config, num_splits, step)
            report['diagnostic_helpers'] = {
                'hook_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'host_helper_sha256': hashlib.sha256(Path(rollout_diagnostics.__file__).read_bytes()).hexdigest(),
                'acceptance_gate_unchanged': True,
            }
            return report
        finally:
            tuning._compare = original_compare
            initial_repetitions.clear()
    return benchmark


def install(tuning=None):
    if tuning is None:
        import kv_tuning as tuning
    if hashlib.sha256(Path(tuning.__file__).read_bytes()).hexdigest() != EXPECTED_TUNING_SHA256:
        raise RuntimeError('Diagnostic hook refused an unpinned KV benchmark')
    if hashlib.sha256(Path(rollout_diagnostics.__file__).read_bytes()).hexdigest() != EXPECTED_DIAGNOSTICS_SHA256:
        raise RuntimeError('Diagnostic hook refused an unpinned host diagnostic helper')
    if getattr(tuning, '_geo3k_host_diagnostics_installed', False):
        raise RuntimeError('KV diagnostic hook is already installed')
    tuning._benchmark = make_benchmark_wrapper(tuning, tuning._benchmark)
    tuning._geo3k_host_diagnostics_installed = True
