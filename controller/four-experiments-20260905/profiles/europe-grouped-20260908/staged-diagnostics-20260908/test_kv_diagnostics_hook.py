"""Exercise the unchanged full-length acceptance gate with reporting installed."""
import contextlib
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import kv_diagnostics_hook as hook

path = Path('/home/rebecca/controller/four-experiments-20260905/geo3k-east5-v6e32/test_kv_tuning.py')
spec = importlib.util.spec_from_file_location('pinned_kv_gate_tests', path)
gate_tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate_tests)


class ExistingGateWithDiagnostics(gate_tests.KVGateTest):
    @contextlib.contextmanager
    def harness(self, **kwargs):
        with super().harness(**kwargs) as state:
            hook.install(state.tuning)
            original_compare = state.tuning._compare
            try:
                yield state
            finally:
                self.assertIs(state.tuning._compare, original_compare)

    def test_late_mismatch_records_position_and_repeat_identity(self):
        with self.harness(corruption='late_token') as state:
            state.invoke()
            report = json.loads((state.root / 'kv-cache-profile.json').read_text())
            self.assertFalse(report['selected_fast_path'])
            checks = report['rows'][1]['parity']['repetitions']
            for check in checks:
                self.assertFalse(check['passed'])
                details = check['diagnostic']
                first = details['first_token_difference']
                self.assertEqual((first['original_chunk_index'], first['row'], first['completion_position']), (0, 0, 2047))
                self.assertTrue(details['variant_self_repeat']['exact'])
            self.assertTrue(report['diagnostic_helpers']['acceptance_gate_unchanged'])

    def test_nonrepeatable_candidate_detected_without_gate_change(self):
        with self.harness(corruption='first_repeat_only') as state:
            state.invoke()
            report = json.loads((state.root / 'kv-cache-profile.json').read_text())
            self.assertFalse(report['selected_fast_path'])
            checks = report['rows'][1]['parity']['repetitions']
            self.assertTrue(checks[0]['diagnostic']['variant_self_repeat']['exact'])
            self.assertFalse(checks[1]['diagnostic']['variant_self_repeat']['exact'])

    def test_diagnostic_error_does_not_change_original_gate(self):
        for corruption in (None, 'late_token'):
            with self.harness(corruption=corruption) as state:
                with patch.object(hook.rollout_diagnostics, 'compare_outputs', side_effect=ValueError('report only')):
                    state.invoke()
                report = json.loads((state.root / 'kv-cache-profile.json').read_text())
                self.assertEqual(report['selected_fast_path'], corruption is None)
                self.assertEqual(report['rows'][1]['parity']['repetitions'][0]['diagnostic']['error_type'], 'ValueError')


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ExistingGateWithDiagnostics)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
