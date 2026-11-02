import unittest
from types import SimpleNamespace
from gemma_direct_sync_guard import wrap_update


class DirectSyncTest(unittest.TestCase):
    def sampler(self, model='gemma4-26b', direct=True):
        return SimpleNamespace(
            config=SimpleNamespace(additional_config={'maxtext_config': {'model_name': model}}),
            _direct_maxtext_sync=direct, _converter=object(),
            to_hf_key_mappings={}, transformer_state='target')

    def test_stored_converter_does_not_skip_unrolling(self):
        calls = []
        def unroll(source):
            calls.append(('unroll', source)); return 'unrolled'
        def validate(source, target):
            calls.append(('validate', source, target)); return 48
        def parent(sampler, source, filters):
            calls.append(('parent', source)); return 'synced'
        def legacy(*args):
            self.fail('Legacy skip-unroll path was called')
        update = wrap_update(legacy, parent, unroll, validate)
        self.assertEqual(update(self.sampler(), 'scanned'), 'synced')
        self.assertEqual(calls, [('unroll', 'scanned'),
                                ('validate', 'unrolled', 'target'), ('parent', 'unrolled')])

    def test_failed_coverage_prevents_transfer(self):
        def forbidden(*args):
            self.fail('Transfer was called without coverage')
        update = wrap_update(forbidden, forbidden, lambda x: x, lambda *_: 0)
        with self.assertRaises(ValueError):
            update(self.sampler(), 'source')

    def test_other_models_unchanged(self):
        update = wrap_update(lambda *_: 'legacy', None, None, None)
        self.assertEqual(update(self.sampler(model='qwen3.5-35b-a3b'), 'source'), 'legacy')
        self.assertEqual(update(self.sampler(direct=False), 'source'), 'legacy')

    def test_mappings_fail_closed(self):
        sampler = self.sampler(); sampler.to_hf_key_mappings = {'unexpected': 'mapping'}
        with self.assertRaises(ValueError):
            wrap_update(None, None, None, None)(sampler, 'source')


if __name__ == '__main__':
    unittest.main()
