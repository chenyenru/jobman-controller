"""Protocol tests against the actual producer backend, without JAX/TPU loads."""
import base64
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

import shared_inference_worker as worker
import shared_inference_finalize as finalize
from shared_chunks import SharedChunks, SCHEDULE, canonical, digest, logical_manifest


def backend_class():
    path = Path('/home/rebecca/repo/AfterPretraining/eval/backend.py')
    spec = importlib.util.spec_from_file_location('shared_test_real_backend', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.OlmesEasyDeLModel


class Adapter:
    tokenizer = SimpleNamespace()
    max_length = 8192
    max_gen_toks = 12

    def __init__(self):
        self.calls = []
        self.metadata = []
        self.surge = SimpleNamespace(take_generation_metadata=self.take_metadata)

    def tok_encode(self, text, **kwargs):
        return list(text.encode())

    def take_metadata(self):
        result, self.metadata = self.metadata, []
        return result

    def generate_until(self, arguments):
        self.calls.append(arguments)
        self.metadata = [dict(raw_text='raw answer', generated_token_count=3,
                              raw_token_ids=[1, 2, 3]) for _ in arguments]
        return ['answer'] * len(arguments)


def prepared(tmp_path):
    klass = backend_class()
    adapter = Adapter()
    model = klass(adapter, checkpoint_identity={
        'model_revision': worker.REVISIONS[20], 'compatibility_patch': 'pinned-test',
        'axis_dims': [4, 1, 1, 1, 1], 'generation_seed': 0},
        prediction_checkpoint_dir=tmp_path / 'checkpoints', prediction_checkpoint_interval=8)
    requests = [SimpleNamespace(context='problem-' + str(i), stop_sequences=['stop'],
                  generation_kwargs={'num_return_sequences': 32, 'temperature': .6 if i % 2 else .8})
                for i in range(120)]
    prepare, generate = worker.producer_parts(klass.generate_until_verbose)
    data = prepare(model, requests)
    manifest_path = data['checkpoint'] / 'manifest.json'
    config = dict(work_dir=str(tmp_path / 'session'), manifest_path=str(manifest_path),
        worker_id='b' * 32, external_run_id='c' * 32, experiment_id='olmo20',
        producer_identity={'pid': 1, 'pid_start_ticks': '2', 'boot_id': 'boot',
           'resource_id': 'queue:0', 'tpu_name': 'tpu', 'zone': 'us-east5-b',
           'worker_index': 0, 'external_run_id': 'c' * 32})
    return klass, model, requests, data, generate, config


def claim_for(config, data, number):
    manifest = json.loads(Path(config['manifest_path']).read_text())
    logical_hash = digest(canonical(logical_manifest(manifest)))
    seed = int.from_bytes(hashlib.sha256(canonical([SCHEDULE, 0, config['experiment_id'],
        manifest['checkpoint_identity']['model_revision'], logical_hash, number])).digest()[:4], 'big')
    return dict(status='claimed', chunk_number=number, indices=data['chunks'][number],
        experiment_id=config['experiment_id'],
        request_hashes=[data['request_hashes'][i] for i in data['chunks'][number]],
        claim_token='d' * 32, chunk_seed=seed, sampling_schedule=SCHEDULE,
        logical_manifest_sha256=logical_hash)


def test_actual_backend_expansion_and_noncontiguous_chunk_mapping(tmp_path):
    _, model, _, data, generate, config = prepared(tmp_path)
    assert len(data['arguments']) == 3840 and len(data['chunks']) == 480
    # Effective kwargs group equal temperatures: chunk4 belongs to problem2,
    # not problem1, so deriving indices as chunk_number*8 would corrupt work.
    assert data['chunks'][4] == list(range(64, 72))
    claim = claim_for(config, data, 4)

    class Broker:
        calls = []
        def request(self, path, payload):
            self.calls.append(path)
            if path == '/claim':
                return claim if self.calls.count('/claim') == 1 else {'status': 'done'}
            rows = [json.loads(line) for line in base64.b64decode(payload['data_b64']).splitlines()]
            assert [r['index'] for r in rows] == list(range(64, 72))
            assert all(r['response']['continuation'] == 'raw answer' for r in rows)
            assert all(r['response']['parsed_continuation'] == 'answer' for r in rows)
            return dict(durable=True, chunk_number=4)

    broker = Broker()
    seeds = []
    session = worker.Session(config, broker=broker, sleeper=lambda _: None)
    with pytest.raises(SystemExit) as done:
        session.run(model, data, generate, lambda surge, seed: seeds.append(seed))
    assert done.value.code == 0
    assert len(model.adapter.calls) == 1 and len(model.adapter.calls[0]) == 8
    assert all(context == 'problem-2' for context, _ in model.adapter.calls[0])
    assert seeds == [claim['chunk_seed']]
    assert broker.calls == ['/claim', '/complete', '/claim']


def test_network_failure_retries_exact_saved_completion_before_next_claim(tmp_path):
    _, model, _, data, generate, config = prepared(tmp_path)
    claim = claim_for(config, data, 301)

    class Broker:
        paths = []
        payloads = []
        def request(self, path, payload):
            self.paths.append(path)
            if path == '/claim':
                return claim if self.paths.count(path) == 1 else {'status': 'done'}
            self.payloads.append(payload)
            assert (Path(config['work_dir']) / 'pending-completion.json').is_file()
            if len(self.payloads) == 1:
                raise OSError('ACK lost after server persisted bytes')
            return dict(durable=True, chunk_number=301)

    broker = Broker()
    session = worker.Session(config, broker=broker, sleeper=lambda _: None)
    with pytest.raises(SystemExit):
        session.run(model, data, generate, lambda *_: None)
    assert broker.paths == ['/claim', '/complete', '/complete', '/claim']
    assert broker.payloads[0] == broker.payloads[1]
    assert len(model.adapter.calls) == 1
    assert not session.pending.exists()


def test_pending_result_restart_is_acked_without_regeneration(tmp_path):
    _, model, _, data, generate, config = prepared(tmp_path)
    class Broker:
        paths = []
        def request(self, path, payload):
            self.paths.append(path)
            return dict(durable=True, chunk_number=17) if path == '/complete' else dict(status='done')
    broker = Broker()
    session = worker.Session(config, broker=broker, sleeper=lambda _: None)
    worker.atomic_json(session.pending, dict(chunk_number=17, data_b64='persisted', claim_token='old'))
    with pytest.raises(SystemExit):
        session.run(model, data, generate, lambda *_: pytest.fail('must not reseed/regenerate'))
    assert broker.paths == ['/complete', '/claim'] and not model.adapter.calls


def test_executor_rng_not_unrelated_random_state_is_reset():
    manager = SimpleNamespace(rng_key='old', _empty_sharding='mesh')
    surge = SimpleNamespace(runner=SimpleNamespace(executor_manager=manager))
    jax = SimpleNamespace(random=SimpleNamespace(PRNGKey=lambda seed: ('key', seed)),
                          device_put=lambda key, mesh: (key, mesh))
    worker.reset_rng(surge, 1234, jax)
    assert manager.rng_key == (('key', 1234), 'mesh')
    manager.rng_key = 'advanced'
    worker.reset_rng(surge, 1234, jax)
    assert manager.rng_key == (('key', 1234), 'mesh')
    with pytest.raises(RuntimeError):
        worker.reset_rng(SimpleNamespace(), 1234, jax)


def test_object_mount_is_rejected_before_any_path_resolution(monkeypatch):
    original = Path.read_text
    def read(path, *args, **kwargs):
        if str(path) == '/proc/self/mountinfo':
            return '1 0 8:1 / / rw - ext4 /dev/disk rw\n2 1 0:2 / /object-bucket rw - fuse.gcsfuse bucket rw\n'
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', read)
    monkeypatch.setattr(Path, 'resolve', lambda *args, **kwargs: pytest.fail('must not touch object mount'))
    with pytest.raises(RuntimeError, match='local filesystem required'):
        worker.local('/object-bucket/unknown/artifact')


def test_runtime_streams_stay_on_producing_worker_after_handshake(tmp_path):
    code = '''
import sys
from shared_inference_worker import redirect_runtime_logs
print('BOOTSTRAP_READY compact-handshake',flush=True)
redirect_runtime_logs(sys.argv[1])
print('verbose-engine-output',flush=True)
print('verbose-engine-error',file=sys.stderr,flush=True)
'''
    result = subprocess.run([sys.executable, '-c', code, str(tmp_path / 'work')],
        env=dict(os.environ, PYTHONPATH=str(Path(worker.__file__).parent)),
        capture_output=True, text=True, check=True)
    assert result.stdout.startswith('BOOTSTRAP_READY compact-handshake\nWORKER_LOG_READY ')
    assert 'verbose-engine' not in result.stdout and result.stderr == ''
    log = tmp_path / 'work/worker.log'
    assert log.read_text() == 'verbose-engine-output\nverbose-engine-error\n'
    assert log.stat().st_mode & 0o777 == 0o600
    assert log.parent.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize('owners', [[], None, [123]])
def test_startup_gate_accepts_only_affirmatively_idle_kernel_evidence(monkeypatch, owners):
    import inference_worker
    calls = []
    def device_pids(family, count):
        calls.append((family, count))
        return owners
    monkeypatch.setattr(inference_worker, 'device_pids', device_pids)
    if owners == []:
        worker.require_device_idle('vfio', 8)
    else:
        with pytest.raises(RuntimeError, match='occupied or device ownership is unknown'):
            worker.require_device_idle('vfio', 8)
    assert calls == [('vfio', 8)]


@pytest.mark.parametrize('zone',['us-east5-b','asia-northeast1-b','europe-west4-a'])
def test_capsule_dependencies_win_over_global_environment_in_original_path_order(tmp_path, monkeypatch,zone):
    prior = tmp_path / 'prior'
    deps = tmp_path / 'capsule-dependencies'
    fallback = tmp_path / 'global-site'
    for path in [prior / 'code/repo', prior / 'code/olmes', prior / 'runtime',
                 prior / 'code/workflow', deps / 'lib/python3.12/site-packages', fallback]:
        path.mkdir(parents=True, exist_ok=True)
    (prior / 'venv').symlink_to(deps, target_is_directory=True)
    module = 'verified_dependency'
    (deps / f'lib/python3.12/site-packages/{module}.py').write_text('SOURCE="capsule"\n')
    (fallback / f'{module}.py').write_text('SOURCE="wrong-global-environment"\n')
    source_prior = '/home/rebecca/olmo3-base-tailsft-olmes-20260901'
    source_deps = '/home/rebecca/olmo3-base-math500-20260831/venv'
    def local(path):
        text = str(path)
        if text == source_prior or text.startswith(source_prior + '/'):
            path = prior / text[len(source_prior):].lstrip('/')
        elif text == source_deps or text.startswith(source_deps + '/'):
            path = deps / text[len(source_deps):].lstrip('/')
        return Path(path).resolve()
    monkeypatch.setattr(worker, 'local', local)
    monkeypatch.setattr(worker.sys, 'path', [str(fallback)])
    config = dict(zone=zone, repo_root=source_prior + '/code/repo',
        olmes_dir=source_prior + '/code/olmes', workflow_dir=source_prior + '/code/workflow',
        extra_sys_path=[source_prior + '/runtime', source_prior + '/venv/lib/python3.12/site-packages'])
    installed = worker.install_runtime_paths(config)
    assert installed == [prior / 'code/repo', prior / 'code/olmes', prior / 'runtime',
                         deps / 'lib/python3.12/site-packages', prior / 'code/workflow']
    selected = importlib.machinery.PathFinder.find_spec(module, worker.sys.path)
    assert selected.origin == str(deps / f'lib/python3.12/site-packages/{module}.py')
    with pytest.raises(RuntimeError, match='capsule-pinned dependency environment'):
        worker.install_runtime_paths(dict(config, extra_sys_path=[source_prior + '/runtime']))


def test_controller_emits_capsule_dependency_path_only_for_canonical_and_asia():
    source = Path(worker.__file__).parent / 'shared_inference_controller.py'
    tree = ast.parse(source.read_text())
    keyword = next(node for node in ast.walk(tree) if isinstance(node, ast.keyword) and node.arg == 'extra_sys_path')
    expression = compile(ast.Expression(keyword.value), str(source), 'eval')
    for zone in ['us-east5-b', 'asia-northeast1-b', 'europe-west4-a', 'us-central2-b']:
        paths = eval(expression, {'shape': {'prior': '/pinned/prior'}, 'resource': {'zone': zone}})
        assert paths == (['/pinned/prior/runtime'] if zone == 'us-central2-b' else
                         ['/pinned/prior/runtime', '/pinned/prior/venv/lib/python3.12/site-packages'])


@pytest.mark.parametrize('shape,expected',[
    ({'workers':8,'chips':4},{'expected_process_count':8,'expected_device_count':32}),
    ({'workers':1,'chips':8},{'expected_process_count':1,'expected_device_count':8}),
    ({'workers':1,'chips':4},{'expected_process_count':1,'expected_device_count':4}),
])
def test_controller_binds_exact_global_topology_into_worker_environment(shape,expected):
    controller_source = Path(worker.__file__).parent / 'shared_inference_controller.py'
    controller_tree = ast.parse(controller_source.read_text())
    config_call = next(node for node in ast.walk(controller_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict'
        and {'expected_process_count','expected_device_count'} <= {kw.arg for kw in node.keywords})
    values = {kw.arg: eval(compile(ast.Expression(kw.value),str(controller_source),'eval'),
        {'shape': shape}) for kw in config_call.keywords
        if kw.arg in {'expected_process_count','expected_device_count'}}
    assert values == expected

    worker_tree = ast.parse(Path(worker.__file__).read_text())
    update_call = next(node for node in ast.walk(worker_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'update'
        and {'EXPECTED_PROCESS_COUNT','EXPECTED_DEVICE_COUNT'} <= {kw.arg for kw in node.keywords})
    environment = {kw.arg: eval(compile(ast.Expression(kw.value),worker.__file__,'eval'),
        {'config': values}) for kw in update_call.keywords
        if kw.arg in {'EXPECTED_PROCESS_COUNT','EXPECTED_DEVICE_COUNT'}}
    assert environment == {key.upper():str(value) for key,value in expected.items()}


def test_wrong_request_hash_or_seed_never_calls_generation(tmp_path):
    _, model, _, data, generate, config = prepared(tmp_path)
    claim = claim_for(config, data, 2)
    claim['chunk_seed'] ^= 1
    broker = SimpleNamespace(request=lambda *_: claim)
    with pytest.raises(RuntimeError, match='deterministic schedule'):
        worker.Session(config, broker=broker).run(model, data, generate)
    assert not model.adapter.calls


def test_runtime_configuration_overrides_v4_prefix_default_without_relaxing_manifest(tmp_path):
    _, _, _, _, _, config = prepared(tmp_path)
    trusted = json.loads(Path(config['manifest_path']).read_text())
    trusted['checkpoint_identity']['enable_prefix_caching'] = False
    trusted['checkpoint_identity']['tool_parser'] = None
    # Execute the real closure installed into base._config, not a parallel
    # implementation. Old v4's default was True; canonical is explicitly False.
    tree = ast.parse(Path(worker.__file__).read_text())
    closure = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'configuration')
    namespace = dict(original_config=lambda _: dict(generation_seed=0, limit=None, enable_prefix_caching=True),
        config={'chips': 4}, session=SimpleNamespace(trusted=trusted, work=tmp_path))
    exec(compile(ast.Module(body=[closure], type_ignores=[]), worker.__file__, 'exec'), namespace)
    actual_config = namespace['configuration'](SimpleNamespace())
    assert actual_config['enable_prefix_caching'] is False
    assert 'tool_parser' in actual_config and actual_config['tool_parser'] is None
    mismatched = copy.deepcopy(trusted)
    mismatched['checkpoint_identity']['enable_prefix_caching'] = True
    with pytest.raises(RuntimeError, match='trusted logical benchmark protocol'):
        worker.matching_manifests(mismatched, trusted)
    missing_tool_parser = copy.deepcopy(trusted)
    del missing_tool_parser['checkpoint_identity']['tool_parser']
    with pytest.raises(RuntimeError, match='trusted logical benchmark protocol'):
        worker.matching_manifests(missing_tool_parser, trusted)
    trusted['checkpoint_identity']['tool_parser'] = 'unsupported-parser'
    with pytest.raises(RuntimeError, match='explicit canonical null tool parser'):
        namespace['configuration'](SimpleNamespace())
    trusted['checkpoint_identity']['tool_parser'] = None
    trusted['checkpoint_identity']['enable_prefix_caching'] = 'false'
    with pytest.raises(RuntimeError, match='boolean prefix caching'):
        namespace['configuration'](SimpleNamespace())


def engine_fixture(tmp_path):
    canonical_source = Path('/home/rebecca/repo/AfterPretraining/eval/engine.py').read_text()
    omitted_identity = '        "tool_parser": config.get("tool_parser") or None,\n'
    omitted_options = ('    if "tool_parser" in config:\n'
        '        # EasyDeL treats None as auto-detect; empty string explicitly disables it.\n'
        '        options["tool_parser"] = config["tool_parser"]\n')
    old_source = canonical_source.replace(omitted_identity, '').replace(omitted_options, '')
    assert hashlib.sha256(old_source.encode()).hexdigest() == worker.LEGACY_V4_ENGINE_SHA256
    old_path = tmp_path / 'old_engine.py'
    old_path.write_text(old_source)

    def functions(source, path):
        tree = ast.parse(source)
        selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name in {'_inference_checkpoint_identity', '_esurge_options'}]
        namespace = dict(Any=Any, _effective_extra_eos_token_ids=lambda _: None,
            _is_olmo3_model=lambda _: False, _olmo3_layer_rope_patch_identity=lambda *_: None,
            _effective_inference_top_k=lambda _: 0, _attention_mechanism_name=lambda _: 'ragged_page_attention_v3')
        for node in ast.walk(ast.Module(body=selected, type_ignores=[])):
            if isinstance(node, ast.Name) and node.id.isupper():
                namespace[node.id] = 'unchanged-' + node.id
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
        return SimpleNamespace(__file__=str(path), **{n.name: namespace[n.name] for n in selected})

    canonical_path = tmp_path / 'canonical_engine.py'
    canonical_path.write_text(canonical_source)
    return functions(old_source, old_path), functions(canonical_source, canonical_path), old_source


def test_exact_old_engine_new_identity_matches_canonical_only_for_explicit_none(tmp_path):
    old, canonical_engine, _ = engine_fixture(tmp_path)
    config = dict(model='/local/olmo3-runtime-model', tool_parser=None, generation_seed=0,
        max_model_len=8192, max_num_seqs=32, hbm_utilization=.8, page_size=64,
        enable_prefix_caching=False, axis_dims=[4, 1, 1, 1, 1])
    original = old._inference_checkpoint_identity(config, '0.3', worker.REVISIONS[20])
    assert 'tool_parser' not in original
    label = worker.install_engine_identity_compat(old, old.__file__, worker.LEGACY_V4_ENGINE_SHA256)
    assert label == worker.LEGACY_V4_IDENTITY_ADAPTER
    assert old._inference_checkpoint_identity(config, '0.3', worker.REVISIONS[20]) == \
        canonical_engine._inference_checkpoint_identity(config, '0.3', worker.REVISIONS[20])
    assert 'tool_parser' not in original  # Never mutate the legacy identity object.
    for invalid in [{k: v for k, v in config.items() if k != 'tool_parser'},
                    dict(config, tool_parser=''), dict(config, tool_parser='named-parser')]:
        with pytest.raises(RuntimeError, match='requires explicit null'):
            old._inference_checkpoint_identity(invalid, '0.3', worker.REVISIONS[20])
    old._esurge_options = lambda _: {'tool_parser': 'unexpected'}
    with pytest.raises(RuntimeError, match='semantics changed'):
        old._inference_checkpoint_identity(config, '0.3', worker.REVISIONS[20])


def test_engine_adapter_rejects_unexpected_source_path_hash_and_preexisting_identity(tmp_path):
    old, canonical_engine, original_source = engine_fixture(tmp_path)
    original_function = canonical_engine._inference_checkpoint_identity
    assert worker.install_engine_identity_compat(canonical_engine, canonical_engine.__file__) is None
    assert canonical_engine._inference_checkpoint_identity is original_function
    with pytest.raises(RuntimeError, match='runtime path'):
        worker.install_engine_identity_compat(old, canonical_engine.__file__)
    with pytest.raises(RuntimeError, match='registered producer'):
        worker.install_engine_identity_compat(old, old.__file__, worker.CANONICAL_ENGINE_SHA256)
    # Runtime monkeypatches must not silently overwrite even an unexpected
    # preexisting None field; source-file fingerprint alone is insufficient.
    namespace = {}
    exec(compile('def altered(config, *args):\n return {"tool_parser": None}\n', old.__file__, 'exec'), namespace)
    old._inference_checkpoint_identity = namespace['altered']
    worker.install_engine_identity_compat(old, old.__file__)
    config = dict(tool_parser=None, max_model_len=8192, max_num_seqs=32, hbm_utilization=.8,
                  page_size=64, enable_prefix_caching=False)
    with pytest.raises(RuntimeError, match='unexpectedly already defines'):
        old._inference_checkpoint_identity(config, '0.3', worker.REVISIONS[20])
    Path(old.__file__).write_text(original_source + '\n')
    with pytest.raises(RuntimeError, match='unrecognized engine source'):
        worker.install_engine_identity_compat(old, old.__file__)


def test_finalizer_requires_all_chunks_and_never_generates(tmp_path):
    klass, model, requests, data, _, config = prepared(tmp_path)
    session = worker.Session(config, broker=SimpleNamespace())
    directory = data['checkpoint']
    final_directory = tmp_path / 'assembled-finalizer'
    worker.install_hook(klass, session, finalize_dir=final_directory)
    with pytest.raises(FileNotFoundError):
        model.generate_until_verbose(requests)
    assert not model.adapter.calls
    for number, indices in enumerate(data['chunks']):
        model._write_generation_chunk(directory / f'predictions-{number:06d}.jsonl', indices,
            data['request_hashes'], [dict(continuation='retained', num_tokens=1)] * 8)
    ledger = SharedChunks(tmp_path / 'finalizer-ledger')
    manifest = json.loads((directory / 'manifest.json').read_text())
    ledger.add_experiment(config['experiment_id'], manifest)
    ledger.import_directory(config['experiment_id'], directory, {'source': 'canonical'})
    ledger.finalize(config['experiment_id'], final_directory)
    result = model.generate_until_verbose(requests)
    assert len(result) == 3840 and all(r['continuation'] == 'retained' for r in result)
    assert not model.adapter.calls
    provenance = worker.finalizer_provenance(final_directory, config['experiment_id'], manifest)
    assert provenance['run_kind'] == 'shared-shard-finalizer'
    result_dir = tmp_path / 'metrics-result'
    result_dir.mkdir()
    worker.atomic_json(result_dir / 'protocol-manifest.json', dict(complete=True,
        checkpoint_step=20, seed=0, model='dureduck/Olmo-3-7B-PostTraining8K-SFT-step-20',
        model_revision=worker.REVISIONS[20], protocol='olmo3-posttraining8k-step20-aime2225-tailsft-v1',
        request_count=3840, sample_count=120,
        aime_dataset_revision='73e1eba765ad5847cdb5d1e2e7aaf7b22b585798',
        olmes_revision='5a51f502d463b8cdc4a2dcad7d7096c41ff1197e', **provenance))
    with pytest.raises(FileNotFoundError):
        finalize.validate(final_directory, result_dir, config['experiment_id'], 20)
    worker.atomic_json(result_dir / 'metrics.json', {'aime': {'exact_match': 0.5}})
    worker.atomic_json(result_dir / 'metrics-all.jsonl', {'aime': {'exact_match': 0.5}})
    verified = finalize.validate(final_directory, result_dir, config['experiment_id'], 20)
    assert verified['experiment_complete'] is True and verified['state'] == 'SUCCEEDED'
    with pytest.raises(RuntimeError, match='protocol/provenance'):
        finalize.validate(final_directory, result_dir, config['experiment_id'], 40)
    (final_directory / 'predictions-000479.jsonl').write_text('{}\n')
    with pytest.raises(RuntimeError, match='checksum mismatch'):
        model.generate_until_verbose(requests)


def test_real_ledger_worker_completion_protocol(tmp_path):
    _, model, _, data, generate, config = prepared(tmp_path)
    ledger = SharedChunks(tmp_path / 'ledger')
    manifest = json.loads(Path(config['manifest_path']).read_text())
    ledger.add_experiment(config['experiment_id'], manifest)
    registration = ledger.register_worker(config['experiment_id'], config['producer_identity'])
    config.update(registration)
    class Broker:
        done = False
        def request(self, path, payload):
            if path == '/claim':
                return {'status': 'done'} if self.done else ledger.claim(config['worker_id'])
            self.done = True
            return ledger.complete(config['worker_id'], payload['claim_token'], payload['chunk_number'],
                base64.b64decode(payload['data_b64']), payload['producer_manifest'], payload['producer_identity'])
    with pytest.raises(SystemExit):
        worker.Session(config, broker=Broker()).run(model, data, generate, lambda *_: None)
    assert ledger.status(config['experiment_id'])['completed'] == 8
