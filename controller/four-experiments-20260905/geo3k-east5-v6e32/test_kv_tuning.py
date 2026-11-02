"""CPU gate/control-flow tests; synthetic times are never TPU speed evidence."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np


class KVGateTest(unittest.TestCase):
    @contextlib.contextmanager
    def harness(self, *, corruption=None, fail=None, speed=7.0, receipt_step=20,
                topology=1, missing_receipt=False, wandb_error=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source' / 'qwen3vl'
            (source / 'grpo').mkdir(parents=True)
            runtime_file = source / 'grpo' / 'runtime.py'
            runtime_file.write_text('immutable runtime')
            (source / 'model.py').write_text('immutable model')
            helper_file = root / 'kv_update.py'
            helper_file.write_text('helper provenance')
            receipt = {'step': receipt_step, 'rollout_step': 5, 'sha256': 'a' * 64,
                       'transport': 'huggingface', 'revision': 'b' * 40, 'bytes': 19000}
            receipt_path = root / 'fleet-restored-test-token.json'
            if not missing_receipt:
                receipt_path.write_text(json.dumps(receipt))
            runtime = types.ModuleType('qwen3vl.grpo.runtime')
            runtime.__file__ = str(runtime_file)
            helper = types.ModuleType('kv_update')
            helper.__file__ = str(helper_file)
            helper.FAST_PATH = False
            jax = types.ModuleType('jax')
            jax.process_count = lambda: topology
            cleared = []
            jax.clear_caches = lambda: cleared.append(helper.FAST_PATH)
            resolver_calls = []

            def resolve(shapes, **caps):
                resolver_calls.append((np.array(shapes), caps))
                return [tuple(int(value) + 100 for value in shapes[0, 0])]
            runtime.resolve_actor_vision_padding_targets = resolve
            production = []

            def generate_in_chunks(*args):
                production.append({'args': args, 'fast': helper.FAST_PATH,
                                   'target': args[0]._active_vision_padding_target})
                return 'production'
            runtime.generate_in_chunks = generate_in_chunks
            grpo = types.ModuleType('qwen3vl.grpo')
            grpo.runtime = runtime
            wandb = types.SimpleNamespace(run=None)
            if wandb_error:
                def update(*args, **kwargs):
                    raise RuntimeError('telemetry unavailable')
                wandb.run = object()
                wandb.config = types.SimpleNamespace(update=update)
            modules = {'jax': jax, 'kv_update': helper, 'qwen3vl': types.ModuleType('qwen3vl'),
                       'qwen3vl.grpo': grpo, 'wandb': wandb}
            env = {'GEO3K_SHARED': str(root), 'GEO3K_DEPLOYMENT_TOKEN': 'test-token',
                   'GEO3K_RECOVERY_STEP': '20', 'GEO3K_RECOVERY_ROLLOUT_STEP': '5'}
            with patch.dict(sys.modules, modules), patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
                # Do not let another test/session's optional override select a receipt.
                os.environ.pop('GEO3K_RECOVERY_RECEIPT_FILE', None)
                spec = importlib.util.spec_from_file_location('kv_tuning_under_test',
                    Path(__file__).with_name('kv_tuning.py'))
                tuning = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(tuning)
                calls = []
                clock = [0.0]
                counts = {False: 0, True: 0}

                class Rollout:
                    vision_hard_caps = (12345, 99, 23456)
                    _active_vision_padding_target = (99, 4, 77)

                    def measure_vision_shape(self, images):
                        return (sum(image['id'] for image in images) + 1, 9, 73)

                    def set_vision_padding_target(self, target):
                        self._active_vision_padding_target = target

                    # Deliberately no row_seeds argument: production uses scalar RNG.
                    def generate(self, prompts, images, rollout_config):
                        fast = helper.FAST_PATH
                        counts[fast] += 1
                        calls.append({'prompts': list(prompts), 'images': list(images),
                                      'seed': rollout_config.seed,
                                      'max_tokens': rollout_config.max_tokens_to_generate,
                                      'target': self._active_vision_padding_target, 'fast': fast})
                        if fail and fast:
                            raise fail('benchmark interrupted')
                        clock[0] += speed if fast else 10.0
                        tokens = [np.arange(2048, dtype=np.int32) + prompt * 10000
                                  for prompt in prompts]
                        logps = [np.full(2048, -0.5, dtype=np.float32) for _ in prompts]
                        output = types.SimpleNamespace(
                            tokens=tokens, logprobs=logps,
                            left_padded_prompt_tokens=np.asarray([[prompt, rollout_config.seed] for prompt in prompts]),
                            terminated=[False] * len(prompts),
                            text=[f'completion {prompt} {rollout_config.seed}' for prompt in prompts],
                            prompt_seq_len=2)
                        if fast and corruption:
                            if corruption == 'late_token':
                                output.tokens[0][-1] += 1
                            elif corruption == 'text':
                                output.text[0] += ' changed'
                            elif corruption == 'termination':
                                output.terminated[0] = True
                            elif corruption == 'prompt':
                                output.left_padded_prompt_tokens[0, 0] += 1
                            elif corruption == 'nonfinite':
                                output.logprobs[0][-1] = np.nan
                            elif corruption == 'logprob':
                                output.logprobs[0][-1] += 0.0001
                            elif corruption == 'shape':
                                output.logprobs[0] = output.logprobs[0][:-1]
                            elif corruption == 'missing_row':
                                output.tokens.pop()
                            elif corruption == 'first_repeat_only' and counts[fast] == 4:
                                output.tokens[0][-1] += 1
                        if not fast and corruption == 'baseline_nondeterministic' and counts[fast] == 7:
                            output.tokens[0][-1] += 1
                        # Unexpected callee config mutation must not leak even into
                        # the next benchmark call, let alone production generation.
                        rollout_config.seed = -100
                        return output

                rollout = Rollout()
                config = types.SimpleNamespace(max_tokens_to_generate=2048,
                                               return_logprobs=True, seed=6)
                prompts = list(range(56))
                images = [{'id': row} for row in prompts]
                host_config = object()
                tuning.install()
                def invoke(splits=7):
                    return runtime.generate_in_chunks(rollout, prompts, images, config,
                                                       splits, 6, host_config)
                state = types.SimpleNamespace(tuning=tuning, runtime=runtime, helper=helper,
                    invoke=invoke, calls=calls, production=production, config=config,
                    prompts=prompts, images=images, rollout=rollout, root=root, receipt=receipt,
                    resolver_calls=resolver_calls, cleared=cleared, host_config=host_config)
                with patch.object(tuning.time, 'perf_counter', side_effect=lambda: clock[0]):
                    yield state

    def test_exact_production_chunks_seeds_targets_and_provenance(self):
        with self.harness() as state:
            self.assertEqual(state.invoke(), 'production')
            self.assertTrue(state.helper.FAST_PATH)
            self.assertEqual(len(state.calls), 24)  # 3 chunks x (warm + 3) x 2 variants.
            expected_ranges = [list(range(0, 8)), list(range(24, 32)), list(range(48, 56))]
            for number, call in enumerate(state.calls):
                selected = number % 3
                self.assertEqual(call['prompts'], expected_ranges[selected])
                self.assertEqual(call['images'], [state.images[row] for row in expected_ranges[selected]])
                self.assertTrue(all(image is state.images[image['id']] for image in call['images']))
                self.assertEqual(call['seed'], [6000, 6003, 6006][selected])
                self.assertEqual(call['max_tokens'], 2048)
                self.assertEqual(call['target'], (sum(expected_ranges[selected]) + 101, 109, 173))
            for shape, caps in state.resolver_calls:
                self.assertEqual(shape.shape, (1, 1, 3))
                self.assertEqual(caps, {'max_patches': 12345, 'max_windows': 99, 'max_hw': 23456})
            record = state.production[0]
            self.assertTrue(record['fast'])
            self.assertEqual(record['target'], (99, 4, 77))
            self.assertIs(record['args'][1], state.prompts)
            self.assertIs(record['args'][2], state.images)
            self.assertIs(record['args'][3], state.config)
            self.assertEqual(record['args'][4:6], (7, 6))
            self.assertIs(record['args'][6], state.host_config)
            self.assertEqual(state.config.seed, 6)
            report = json.loads((state.root / 'kv-cache-profile.json').read_text())
            self.assertEqual(report['identity']['checkpoint'], state.receipt)
            self.assertEqual(report['identity']['source_model_sha256'],
                             hashlib.sha256(b'immutable model').hexdigest())
            self.assertEqual(report['identity']['kv_helper_sha256'],
                             hashlib.sha256(b'helper provenance').hexdigest())
            self.assertTrue(all(row['parity']['passed'] for row in report['rows']))
            self.assertEqual(report['rows'][1]['parity']['repetitions'][0]['generated_tokens'], 24 * 2048)
            self.assertEqual([chunk['index'] for chunk in report['chunks']], [0, 3, 6])
            self.assertEqual(state.cleared, [False, True])
            state.invoke()
            self.assertEqual(len(state.calls), 24)  # Never rerun on a later rollout.
            self.assertEqual(len(state.production), 2)

    def test_every_parity_violation_rejects_candidate(self):
        for corruption in ('late_token', 'text', 'termination', 'prompt', 'nonfinite',
                           'logprob', 'shape', 'missing_row', 'first_repeat_only', 'baseline_nondeterministic'):
            with self.subTest(corruption=corruption), self.harness(corruption=corruption) as state:
                self.assertEqual(state.invoke(), 'production')
                self.assertFalse(state.helper.FAST_PATH)
                self.assertFalse(state.production[0]['fast'])
                self.assertEqual(state.cleared[-1], False)
                self.assertEqual(state.rollout._active_vision_padding_target, (99, 4, 77))

    def test_five_percent_is_not_sufficient_for_promotion(self):
        with self.harness(speed=9.5) as state:
            state.invoke()
            self.assertFalse(state.helper.FAST_PATH)

    def test_benchmark_exception_falls_back_without_altering_production(self):
        with self.harness(fail=RuntimeError) as state:
            self.assertEqual(state.invoke(), 'production')
            self.assertFalse(state.helper.FAST_PATH)
            self.assertEqual(state.config.seed, 6)
            self.assertEqual(state.production[0]['target'], (99, 4, 77))
            report = json.loads((state.root / 'kv-cache-profile.json').read_text())
            self.assertIn('RuntimeError', report['error'])
            calls = len(state.calls)
            state.invoke()
            self.assertEqual(len(state.calls), calls)

    def test_interrupt_propagates_with_baseline_and_padding_restored(self):
        with self.harness(fail=KeyboardInterrupt) as state:
            with self.assertRaises(KeyboardInterrupt):
                state.invoke()
            self.assertFalse(state.helper.FAST_PATH)
            self.assertEqual(state.rollout._active_vision_padding_target, (99, 4, 77))
            self.assertEqual(state.config.seed, 6)
            self.assertEqual(state.production, [])
            self.assertFalse((state.root / 'kv-cache-profile.json').exists())

    def test_mismatched_or_missing_checkpoint_skips_benchmark(self):
        for options in ({'receipt_step': 40}, {'missing_receipt': True}):
            with self.subTest(options=options), self.harness(**options) as state:
                self.assertEqual(state.invoke(), 'production')
                self.assertEqual(state.calls, [])
                self.assertFalse(state.helper.FAST_PATH)

    def test_wrong_topology_skips_benchmark(self):
        with self.harness(topology=8) as state:
            state.invoke()
            self.assertEqual(state.calls, [])
            self.assertFalse(state.helper.FAST_PATH)

    def test_explicit_receipt_override(self):
        with self.harness(missing_receipt=True) as state:
            path = state.root / 'explicit.json'
            path.write_text(json.dumps(state.receipt))
            with patch.dict(os.environ, {'GEO3K_RECOVERY_RECEIPT_FILE': str(path)}):
                state.invoke()
            self.assertTrue(state.helper.FAST_PATH)

    def test_single_chunk_uses_unmodified_scalar_seed(self):
        with self.harness() as state:
            state.prompts[:] = state.prompts[:8]
            state.images[:] = state.images[:8]
            state.invoke(splits=1)
            self.assertTrue(all(call['seed'] == 6 for call in state.calls))
            self.assertEqual(len(state.calls), 8)

    def test_optional_wandb_failure_does_not_abort_training(self):
        with self.harness(wandb_error=True) as state:
            self.assertEqual(state.invoke(), 'production')
            self.assertTrue(state.helper.FAST_PATH)

    def test_report_write_failure_prevents_promotion(self):
        with self.harness() as state:
            original = Path.write_text
            def write(path, *args, **kwargs):
                if path.name.startswith('kv-cache-profile'):
                    raise OSError('disk full')
                return original(path, *args, **kwargs)
            with patch.object(Path, 'write_text', write):
                self.assertEqual(state.invoke(), 'production')
            self.assertFalse(state.helper.FAST_PATH)
            self.assertEqual(state.production[0]['target'], (99, 4, 77))

    def test_padding_restore_failure_disables_candidate_and_propagates(self):
        with self.harness() as state:
            setter = state.rollout.set_vision_padding_target
            def set_target(target):
                if target == (99, 4, 77):
                    raise RuntimeError('cannot restore padding')
                setter(target)
            with patch.object(state.rollout, 'set_vision_padding_target', set_target):
                with self.assertRaisesRegex(RuntimeError, 'cannot restore padding'):
                    state.invoke()
            self.assertFalse(state.helper.FAST_PATH)
            self.assertEqual(state.production, [])

    def test_wrong_generation_limit_falls_back_instead_of_changing_config(self):
        with self.harness() as state:
            state.config.max_tokens_to_generate = 128
            self.assertEqual(state.invoke(), 'production')
            self.assertEqual(state.calls, [])
            self.assertEqual(state.config.max_tokens_to_generate, 128)
            self.assertFalse(state.helper.FAST_PATH)


if __name__ == '__main__':
    unittest.main()
