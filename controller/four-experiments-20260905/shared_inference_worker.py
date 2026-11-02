"""Exclusive, controller-acknowledged OLMo chunks. Local disk + loopback SSH only.

The pinned producer backend supplies request expansion and response capture via
AST extraction, not a reimplementation of its sampling/normalization protocol.
No missing response is returned to OLMES: generation workers exit after broker
completion; only explicit all-chunks replay may continue to metric finalization.
"""
from __future__ import annotations

import argparse
import ast
import base64
import copy
import contextlib
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from shared_chunks import logical_manifest, canonical as ledger_canonical, digest, SCHEDULE

REVISIONS = {20: '3fe7c5882eb3b978b1b1fae021a1f8a0186e5654',
             40: '1dae65b0c77415649320b8e1cef1f1adc8173cac'}
CANONICAL_ENGINE_SHA256 = '192f8999214d8f818838c189fbf617dd8423743c78bfc39e863ed43731f003e3'
CAPSULE_ENGINE_SHA256 = '65b4186af22a4cd6247ec20167f0b67b404703ca428578fd3e36565dcf2ff112'
LEGACY_V4_ENGINE_SHA256 = '6fddc3f9fe6470165a12719936d317320375ef95d8917ce5fda390f814f0a6c5'
LEGACY_V4_IDENTITY_ADAPTER = 'pinned-v4-explicit-null-tool-parser-identity-v1'
RUNTIME_PREPARATION_LOCK = '/home/rebecca/four-experiments-20260905/shared-olmo/runtime-preparation.lock'
CAPSULE_ZONES = {'us-east5-b', 'asia-northeast1-b', 'europe-west4-a'}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + str(os.getpid()) + '.tmp')
    with temporary.open('w') as stream:
        os.chmod(temporary, 0o600)
        stream.write(canonical(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def local(path):
    # Mount metadata is kernel-local. Spawning findmnt for each of 480 exact
    # artifact reads adds minutes; lexical checking first also avoids touching
    # an object-backed path merely to resolve it. Re-read mounts each call so a
    # newly mounted nested filesystem is never hidden by a stale cache.
    mounts = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        before, after = line.split(' - ', 1)
        mount = before.split()[4]
        mount = re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), mount)
        mounts.append((Path(mount), after.split()[0]))

    def check(candidate):
        matches = [(len(str(mount)), kind) for mount, kind in mounts
                   if candidate == mount or mount in candidate.parents]
        if not matches or max(matches)[1] not in {'ext4', 'xfs', 'btrfs'}:
            raise RuntimeError('local filesystem required: ' + str(candidate))

    path = Path(os.path.abspath(path))
    check(path)
    resolved = path.resolve()
    check(resolved)
    return resolved


def identity():
    return {'pid': os.getpid(),
            'start_ticks': Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19],
            'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}


def redirect_runtime_logs(work):
    """Keep verbose engine output on its producing TPU, not the SSH controller."""
    work = local(work)
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(work, 0o700)
    path = work / 'worker.log'
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise RuntimeError('runtime log must be an owner-owned regular local file')
        os.fchmod(descriptor, 0o600)
        print('WORKER_LOG_READY ' + canonical({'path': str(path), 'pid': os.getpid()}), flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(descriptor, 1)
        os.dup2(descriptor, 2)
    finally:
        os.close(descriptor)
    return path


def require_device_idle(family, count):
    # The shared helper may dismiss fuser warnings only after rigorous kernel
    # evidence proves they concern non-TPU descriptors. Unknown is never idle.
    from inference_worker import device_pids
    if device_pids(family, count) != []:
        raise RuntimeError('accelerator is occupied or device ownership is unknown')


def legacy_preparation_actors(proc=Path('/proc')):
    """Find pre-lock installers/downloaders; inability to inspect is not absence."""
    actors=[]
    for path in proc.iterdir():
        if not path.name.isdecimal() or int(path.name)==os.getpid():continue
        try:
            if path.stat().st_uid!=os.getuid():continue  # Approved installers never use sudo.
            process_stat=(path/'stat').read_text().rsplit(')',1)[1].split()
            if process_stat[0]=='Z':continue
            args=(path/'cmdline').read_bytes().decode().split('\0')
            if not args or not re.fullmatch(r'python(?:[0-9.]+)?',Path(args[0]).name):continue
            command=' '.join(args)
            installer='inference_runtime' in command and re.search(r'\binstall\b',command)
            downloader='prefetch_model.py' in command and '/four-experiments-20260905/' in command
            if installer or downloader:
                actors.append(dict(pid=int(path.name),start_ticks=process_stat[19],
                    kind='legacy-runtime-installer' if installer else 'legacy-model-prefetch'))
        except (FileNotFoundError,ProcessLookupError):continue
        except (OSError,UnicodeError,IndexError) as error:
            raise RuntimeError('runtime preparation process ownership is unknown') from error
    return actors


@contextlib.contextmanager
def runtime_preparation_guard(path=RUNTIME_PREPARATION_LOCK):
    """A surviving installer keeps this lock even if its controller SSH times out."""
    path=local(path)
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    descriptor=os.open(path,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
    try:
        metadata=os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid!=os.getuid():
            raise RuntimeError('unsafe runtime preparation lock')
        try:fcntl.flock(descriptor,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('runtime preparation or evaluator still owns this worker') from error
        actors=legacy_preparation_actors()
        if actors:
            raise RuntimeError('pre-lock preparation actors still present: '+canonical(actors))
        yield
    finally:
        os.close(descriptor)


def checked_manifest(manifest):
    if manifest.get('version') != 2 or manifest.get('request_count') != 3840:
        raise RuntimeError('expected full original 3840-request producer manifest')
    chunks = manifest['chunks']
    hashes = manifest['request_sha256']
    if (len(chunks) != 480 or any(len(c) != 8 for c in chunks)
            or sorted(i for c in chunks for i in c) != list(range(3840))
            or len(hashes) != 3840
            or any(not isinstance(h, str) or not re.fullmatch('[0-9a-f]{64}', h) for h in hashes)):
        raise RuntimeError('invalid full chunk mapping')
    return manifest


def matching_manifests(actual, trusted):
    """Only execution mesh may differ; every other original field must agree."""
    checked_manifest(actual)
    checked_manifest(trusted)
    left, right = copy.deepcopy(actual), copy.deepcopy(trusted)
    for value in (left, right):
        axes = value['checkpoint_identity'].get('axis_dims')
        if axes not in ([4, 1, 1, 1, 1], [8, 1, 1, 1, 1]):
            raise RuntimeError('unvalidated execution mesh')
        if value['checkpoint_identity'].get('generation_shard_count', 1) != 1:
            raise RuntimeError('generation sharding must be controller-exclusive')
    if logical_manifest(left) != logical_manifest(right):
        raise RuntimeError('producer differs from trusted logical benchmark protocol')


def producer_parts(method):
    """Compile exact pinned backend's prefix and inner generation body only."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
    original = tree.body[0]
    loops = [n for n in original.body if isinstance(n, ast.For)
             and ast.unparse(n.target) == '(chunk_number, indices)']
    if len(loops) != 1 or ast.unparse(loops[0].iter) != 'enumerate(chunks)':
        raise RuntimeError('pinned backend chunk loop changed')
    loop = loops[0]
    prefix = copy.deepcopy(original)
    prefix.name = '_prepare_shared'
    prefix.body = original.body[:original.body.index(loop)] + [ast.parse(
        'return dict(arguments=arguments, context_token_counts=context_token_counts, '
        'chunks=chunks, checkpoint=checkpoint, request_hashes=request_hashes, '
        'take_metadata=take_metadata, take_counts=take_counts)').body[0]]
    starts = [i for i, n in enumerate(loop.body) if isinstance(n, ast.Assign)
              and ast.unparse(n.targets[0]) == 'grouped_arguments']
    ends = [i for i, n in enumerate(loop.body) if isinstance(n, ast.Assign)
            and ast.unparse(n.targets[0]) == 'chunk_responses']
    if len(starts) != 1 or len(ends) != 1 or ends[0] <= starts[0]:
        raise RuntimeError('pinned backend response capture changed')
    generate = ast.parse('def _generate_shared(self, arguments, context_token_counts, '
                         'indices, take_metadata, take_counts):\n pass').body[0]
    generate.body = copy.deepcopy(loop.body[starts[0]:ends[0] + 1]) + [
        ast.parse('return chunk_responses').body[0]]
    module = ast.fix_missing_locations(ast.Module(body=[prefix, generate], type_ignores=[]))
    namespace = dict(method.__globals__)
    exec(compile(module, inspect.getsourcefile(method), 'exec'), namespace)
    return namespace['_prepare_shared'], namespace['_generate_shared']


def reset_rng(surge, seed, jax=None):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise RuntimeError('chunk seed must be uint32')
    if jax is None:
        import jax
    manager = getattr(getattr(surge, 'runner', None), 'executor_manager', None)
    if manager is None or not hasattr(manager, 'rng_key') or not hasattr(manager, '_empty_sharding'):
        raise RuntimeError('validated eSurge 0.3 RNG manager unavailable')
    # This is the actual executor sampling key, not Python/NumPy's unrelated RNG.
    manager.rng_key = jax.device_put(jax.random.PRNGKey(seed), manager._empty_sharding)


def install_engine_identity_compat(engine, expected_path, expected_sha256=None):
    """Upgrade one audited NEW producer's omitted/None metadata equivalence.

    The exact old source differs only by missing tool_parser identity/argument
    forwarding. Installed eSurge defaults this argument to None (auto-detection),
    so omitted and explicit None agree; empty string/non-null do not. No saved
    manifest is modified, and all other identity fields remain exact.
    """
    actual = local(engine.__file__)
    if actual != local(expected_path):
        raise RuntimeError('imported engine differs from verified runtime path')
    checksum = hashlib.sha256(actual.read_bytes()).hexdigest()
    if expected_sha256 is not None and checksum != expected_sha256:
        raise RuntimeError('imported engine checksum differs from registered producer')
    if checksum in {CANONICAL_ENGINE_SHA256, CAPSULE_ENGINE_SHA256}:
        return None
    if checksum != LEGACY_V4_ENGINE_SHA256:
        raise RuntimeError('unrecognized engine source; identity adaptation refused')
    original = engine._inference_checkpoint_identity
    if Path(inspect.getsourcefile(original)).resolve() != actual:
        raise RuntimeError('engine identity function is not from pinned engine source')

    def producer_identity(config, *args, **kwargs):
        if 'tool_parser' not in config or config['tool_parser'] is not None:
            raise RuntimeError('pinned v4 identity adaptation requires explicit null tool_parser')
        options = engine._esurge_options(config)
        if options.get('tool_parser') is not None:
            raise RuntimeError('pinned v4 runtime tool parser semantics changed')
        result = original(config, *args, **kwargs)
        if 'tool_parser' in result:
            raise RuntimeError('pinned v4 identity unexpectedly already defines tool_parser')
        return dict(result, tool_parser=None)

    engine._inference_checkpoint_identity = producer_identity
    return LEGACY_V4_IDENTITY_ADAPTER


class Broker:
    def __init__(self, config):
        self.url = config['broker_url'].rstrip('/')
        parsed = urllib.parse.urlparse(self.url)
        if (parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost')
                or parsed.port != 8791 or parsed.username or parsed.password
                or parsed.path or parsed.query or parsed.fragment):
            raise RuntimeError('broker must be the loopback SSH reverse tunnel on 8791')
        self.worker_id = config['worker_id']
        self.token = config['bearer_token']
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, endpoint, payload):
        request = urllib.request.Request(self.url + endpoint,
            data=canonical(dict(payload, worker_id=self.worker_id)).encode(),
            headers={'Authorization': 'Bearer ' + self.token, 'Content-Type': 'application/json'})
        try:
            with self.opener.open(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code < 500:
                raise RuntimeError('broker rejected request: HTTP ' + str(error.code)) from error
            raise OSError('broker temporarily unavailable') from error


class Session:
    def __init__(self, config, broker=None, sleeper=time.sleep):
        self.config = config
        self.broker = broker or Broker(config)
        self.work = Path(config['work_dir'])
        self.work.mkdir(parents=True, exist_ok=True)
        self.pending = self.work / 'pending-completion.json'
        self.sleeper = sleeper
        self.trusted = checked_manifest(json.loads(Path(config['manifest_path']).read_text()))
        self.producer_identity = dict(config['producer_identity'])
        self.fatal = None
        self.closed = threading.Event()
        self.claim = None

    def retry(self, endpoint, payload):
        while True:
            if self.fatal:
                raise RuntimeError('broker heartbeat fenced worker') from self.fatal
            try:
                return self.broker.request(endpoint, payload)
            except (OSError, urllib.error.URLError, TimeoutError):
                self.sleeper(10)

    def heartbeat(self):
        while not self.closed.wait(30):
            try:
                self.broker.request('/heartbeat', dict(self.producer_identity,
                    claim_token=(self.claim or {}).get('claim_token')))
            except (OSError, urllib.error.URLError, TimeoutError):
                pass  # Never abandon an uncertain chunk or claim.
            except Exception as error:
                self.fatal = error
                return

    def acknowledge_pending(self):
        if not self.pending.exists():
            return
        payload = json.loads(self.pending.read_text())
        result = self.retry('/complete', payload)
        if result.get('durable') is not True or result.get('chunk_number') != payload['chunk_number']:
            raise RuntimeError('completion not durably acknowledged')
        receipt = self.work / ('ack-' + str(payload['chunk_number']).zfill(6) + '.json')
        atomic_json(receipt, result)
        self.pending.unlink()
        self.claim = None

    def run(self, model, prepared, generate, seed_setter=reset_rng):
        manifest = json.loads((prepared['checkpoint'] / 'manifest.json').read_text())
        matching_manifests(manifest, self.trusted)
        self.acknowledge_pending()  # MUST precede any claim or generation after restart.
        while True:
            claim = self.retry('/claim', {'producer_manifest': manifest})
            if claim['status'] == 'drained':
                # Acknowledge_pending precedes every next claim, so every
                # completed chunk is durably retained before cooperative exit.
                atomic_json(self.work / 'drained.json', {'worker_id': self.config['worker_id'],
                            'producer_identity': self.producer_identity, 'at': time.time()})
                print('SHARED_WORK_DRAINED ' + canonical({'worker_id': self.config['worker_id']}), flush=True)
                raise SystemExit(0)
            if claim['status'] == 'done':
                print('SHARED_WORK_COMPLETE ' + canonical({'worker_id': self.config['worker_id']}), flush=True)
                raise SystemExit(0)  # Never finalize a worker's partial response array.
            if claim['status'] == 'wait':
                self.sleeper(15)
                continue
            if claim['status'] != 'claimed':
                raise RuntimeError('unrecognized broker response')
            self.claim = claim
            number = claim['chunk_number']
            if (type(number) is not int or not 0 <= number < 480
                    or claim['indices'] != manifest['chunks'][number]
                    or claim['request_hashes'] != [manifest['request_sha256'][i] for i in claim['indices']]):
                raise RuntimeError('claim does not match exact local original requests')
            logical_hash = digest(ledger_canonical(logical_manifest(manifest)))
            material = [SCHEDULE, 0, self.config['experiment_id'],
                        manifest['checkpoint_identity']['model_revision'], logical_hash, number]
            expected_seed = int.from_bytes(hashlib.sha256(ledger_canonical(material)).digest()[:4], 'big')
            if (claim.get('logical_manifest_sha256') != logical_hash
                    or claim.get('experiment_id') != self.config['experiment_id']
                    or claim.get('sampling_schedule') != SCHEDULE or claim['chunk_seed'] != expected_seed):
                raise RuntimeError('claim seed or logical manifest differs from deterministic schedule')
            atomic_json(self.work / 'active-claim.json', dict(claim, producer_identity=self.producer_identity))
            seed_setter(model.adapter.surge, claim['chunk_seed'])
            indices = claim['indices']
            responses = generate(model, prepared['arguments'], prepared['context_token_counts'],
                                 indices, prepared['take_metadata'], prepared['take_counts'])
            output = prepared['checkpoint'] / ('predictions-' + str(number).zfill(6) + '.jsonl')
            model._write_generation_chunk(output, indices, prepared['request_hashes'], responses)
            data = output.read_bytes()
            model._load_generation_chunk(output, indices, prepared['request_hashes'])
            payload = {'chunk_number': number, 'claim_token': claim['claim_token'],
                       'data_b64': base64.b64encode(data).decode(), 'producer_manifest': manifest,
                       'producer_identity': self.producer_identity,
                       'chunk_seed': claim['chunk_seed'], 'sampling_schedule': SCHEDULE}
            if getattr(self, 'runtime_identity_adapter', None):
                payload['runtime_identity_adapter'] = self.runtime_identity_adapter
            atomic_json(self.work / ('provenance-' + str(number).zfill(6) + '.json'), payload)
            atomic_json(self.pending, payload)
            self.acknowledge_pending()
            print('SHARED_CHUNK_ACK ' + canonical({'chunk_number': number, 'requests': len(indices)}), flush=True)


def finalizer_provenance(directory, experiment_id, manifest):
    directory = local(directory)

    def artifact(name):
        path = local(directory / name)
        if directory not in path.parents:
            raise RuntimeError('artifact escaped local finalizer directory')
        return path

    receipt = json.loads(artifact('COMPLETE.json').read_text())
    raw = artifact('shared-provenance.json').read_bytes()
    provenance = json.loads(raw)
    logical_hash = digest(ledger_canonical(logical_manifest(manifest)))
    if (receipt.get('experiment_id') != experiment_id or receipt.get('completed') != 3840
            or receipt.get('provenance_sha256') != digest(raw)
            or provenance.get('experiment_id') != experiment_id
            or provenance.get('logical_manifest_sha256') != logical_hash
            or provenance.get('kind') != 'derived-shared-chunk-assembly'
            or provenance.get('sampling_schedule') != 'legacy-sequential-seed-0 + ' + SCHEDULE
            or len(provenance.get('chunks', [])) != 480):
        raise RuntimeError('full shared finalizer provenance/receipt mismatch')
    verified_producers = {}
    for number, detail in enumerate(provenance['chunks']):
        data = artifact(f'predictions-{number:06d}.jsonl').read_bytes()
        producer_path = artifact(detail['producer_manifest_path'])
        if producer_path not in verified_producers:
            producer_raw = producer_path.read_bytes()
            matching_manifests(json.loads(producer_raw), manifest)
            verified_producers[producer_path] = digest(producer_raw)
        if (detail.get('chunk_number') != number or detail.get('result_sha256') != digest(data)
                or detail.get('producer_manifest_sha256') != verified_producers[producer_path]):
            raise RuntimeError('full shared finalizer chunk/provenance checksum mismatch')
    return dict(run_kind='shared-shard-finalizer', sampling_schedule=provenance['sampling_schedule'],
                shared_provenance_sha256=digest(raw), logical_manifest_sha256=logical_hash,
                shared_chunk_count=480, original_producer_manifests_preserved=True)


def install_hook(model_class, session, finalize_dir=None):
    prepare, generate = producer_parts(model_class.generate_until_verbose)
    if finalize_dir is not None:
        finalize_dir = local(finalize_dir)

    def shared(self, requests, disable_tqdm=False):
        prepared = prepare(self, requests, disable_tqdm)
        if finalize_dir is None:
            return session.run(self, prepared, generate)
        manifest_path = local(Path(finalize_dir) / 'manifest.json')
        if Path(finalize_dir) not in manifest_path.parents:
            raise RuntimeError('manifest escaped local finalizer directory')
        manifest = json.loads(manifest_path.read_text())
        local_manifest = json.loads((prepared['checkpoint'] / 'manifest.json').read_text())
        matching_manifests(local_manifest, session.trusted)
        matching_manifests(manifest, session.trusted)
        finalizer_provenance(finalize_dir, session.config['experiment_id'], manifest)
        responses = [None] * 3840
        for number, indices in enumerate(manifest['chunks']):
            path = local(Path(finalize_dir) / ('predictions-' + str(number).zfill(6) + '.jsonl'))
            if Path(finalize_dir) not in path.parents:
                raise RuntimeError('chunk escaped local finalizer directory')
            restored = self._load_generation_chunk(path, indices, manifest['request_sha256'])
            if restored is None:
                raise RuntimeError('finalizer refused missing chunk ' + str(number))
            for index in indices:
                responses[index] = restored[index]
        if any(r is None for r in responses):
            raise RuntimeError('finalizer refused incomplete manifest')
        return responses

    model_class.generate_until_verbose = shared


def install_runtime_paths(config):
    """Match the known-good launcher PYTHONPATH order before importing EasyDeL."""
    repo = local(config['repo_root'])
    extras = [local(path) for path in config.get('extra_sys_path', [])]
    if config['zone'] in CAPSULE_ZONES:
        prior = local('/home/rebecca/olmo3-base-tailsft-olmes-20260901')
        expected_site = local(prior / 'venv/lib/python3.12/site-packages')
        expected_target = local('/home/rebecca/olmo3-base-math500-20260831/venv/lib/python3.12/site-packages')
        if (repo != prior / 'code/repo' or expected_site != expected_target
                or not expected_site.is_dir() or expected_site not in extras):
            raise RuntimeError('regional runtime requires the exact capsule-pinned dependency environment')
    paths = [repo, local(config['olmes_dir']), *extras, local(config['workflow_dir'])]
    # Repeated insert(0) reverses precedence and can select a different EasyDeL
    # implementation despite an unchanged Python executable and engine source.
    sys.path[:0] = [str(path) for path in paths]
    return paths


def load_runtime(config, session):
    source = local(config['runner_path'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != config['runner_sha256']:
        raise RuntimeError('pinned wrapper checksum mismatch')
    repo = local(config['repo_root'])
    backend_path = local(repo / 'eval/backend.py')
    if hashlib.sha256(backend_path.read_bytes()).hexdigest() != config['backend_sha256']:
        raise RuntimeError('pinned backend checksum mismatch')
    root = local(config['model_root'])
    receipt = json.loads((root / 'model-manifest.json').read_text())
    if not (receipt.get('verified') is True and receipt.get('checkpoint_step') == config['step']
            and receipt.get('revision') == config['model_revision'] == REVISIONS[config['step']]):
        raise RuntimeError('pinned public Hugging Face model receipt mismatch')
    local((root / 'model-path').read_text().strip())
    for key in ['HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'JAX_COORDINATOR_ADDRESS', 'JAX_PROCESS_ID',
                'JAX_PROCESS_COUNT', 'TPU_PROCESS_BOUNDS', 'TPU_CHIPS_PER_PROCESS_BOUNDS',
                'TPU_VISIBLE_CHIPS', 'RAY_ADDRESS']:
        os.environ.pop(key, None)
    os.environ.update(MODEL_STEP=str(config['step']), MODEL_REPO=f'dureduck/Olmo-3-7B-PostTraining8K-SFT-step-{config["step"]}',
        MODEL_REVISION=config['model_revision'], EVAL_WORK=str(root), EXPECTED_LOCAL_CHIPS=str(config['chips']),
        EXPECTED_PROCESS_COUNT=str(config['expected_process_count']), EXPECTED_DEVICE_COUNT=str(config['expected_device_count']),
        ENABLE_DISTRIBUTED_INIT='0', JAX_PLATFORMS='tpu', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
        TOKENIZERS_PARALLELISM='false', JOBMAN_SHARED_RUN_ID=config['external_run_id'],
        JAX_COMPILATION_CACHE_DIR=str(local(config.get('jax_cache_dir', root / 'jax-cache'))))
    install_runtime_paths(config)
    tree = ast.parse(source.read_text())
    if not isinstance(tree.body[-1], ast.Raise) or ast.unparse(tree.body[-1]) != 'raise SystemExit(base.main())':
        raise RuntimeError('unrecognized pinned runner entrypoint')
    tree.body.pop()
    replaced = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            values = {'REPO': repr(os.environ['MODEL_REPO']), 'REVISION': repr(config['model_revision']),
                      'STEP': repr(config['step']), 'ROOT': 'Path(' + repr(str(root)) + ')',
                      'runtime_model': 'ROOT / "olmo3-runtime-model"'}
            if name in values:
                node.value = ast.parse(values[name], mode='eval').body
                replaced.add(name)
        if isinstance(node, ast.If) and ast.unparse(node.test).startswith('STEP not in '):
            node.test = ast.parse('STEP not in (20, 40)', mode='eval').body
    if replaced != {'REPO', 'REVISION', 'STEP', 'ROOT', 'runtime_model'}:
        raise RuntimeError('pinned wrapper structure changed')
    namespace = {'__file__': str(source), '__name__': 'shared_runtime'}
    exec(compile(ast.fix_missing_locations(tree), str(source), 'exec'), namespace)
    base = namespace['base']
    base.SHARD_COUNT = 1
    original_config = base._config

    def configuration(args):
        result = original_config(args)
        if result.get('generation_seed') != 0 or result.get('limit') is not None:
            raise RuntimeError('benchmark seed/limit changed')
        prefix_caching=session.trusted['checkpoint_identity'].get('enable_prefix_caching')
        if type(prefix_caching) is not bool:
            raise RuntimeError('trusted canonical manifest must specify boolean prefix caching')
        if 'tool_parser' in session.trusted['checkpoint_identity']:
            if session.trusted['checkpoint_identity']['tool_parser'] is not None:
                raise RuntimeError('shared runtime supports only explicit canonical null tool parser')
            result['tool_parser']=None
        result.update(axis_dims=[config['chips'], 1, 1, 1, 1], prediction_checkpoint_interval=8,
            enable_prefix_caching=prefix_caching,
            prediction_checkpoint_dir=str(session.work / 'checkpoints'),
            local_output_dir=str(session.work / 'outputs'), publish_output_dir=str(session.work / 'outputs'),
            generation_shard_count=1, generation_shard_index=0)
        return result

    base._config = configuration
    original_install = base._install_minimal_olmes_surface

    def install(olmes):
        original_install(olmes)
        from eval import backend
        if (local(backend.__file__) != backend_path.resolve()
                or hashlib.sha256(Path(backend.__file__).read_bytes()).hexdigest() != config['backend_sha256']):
            raise RuntimeError('imported backend differs from verified pinned runtime')
        from eval import engine
        session.runtime_identity_adapter = install_engine_identity_compat(engine, repo / 'eval/engine.py',
            session.producer_identity.get('engine_sha256'))
        registered_adapter = session.producer_identity.get('runtime_identity_adapter')
        if registered_adapter != session.runtime_identity_adapter:
            raise RuntimeError('runtime identity adapter differs from registered producer provenance')
        if session.runtime_identity_adapter:
            atomic_json(session.work / 'runtime-identity-adapter.json', dict(
                adapter=session.runtime_identity_adapter, original_engine_sha256=LEGACY_V4_ENGINE_SHA256,
                scope='new producer identity only', tool_parser=None))
        from eval.backend import OlmesEasyDeLModel
        install_hook(OlmesEasyDeLModel, session, config.get('finalize_dir'))

    base._install_minimal_olmes_surface = install
    if config.get('finalize_dir'):
        original_validate = base._validate_final_output

        def validate(configuration):
            result = original_validate(configuration)
            result.update(finalizer_provenance(config['finalize_dir'], config['experiment_id'], session.trusted))
            atomic_json(Path(configuration['local_output_dir']) / 'protocol-manifest.json', result)
            return result

        base._validate_final_output = validate
    sys.argv = ['shared-inference', 'finalize', '--seed', '0', '--shard-index', '0',
                '--work', str(session.work), '--repo-root', str(repo), '--olmes-dir', config['olmes_dir'],
                '--model-path', str(namespace['runtime_model'])]
    return base.main()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['wait'])
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--zone', required=True)
    parser.add_argument('--device-family', choices=['vfio', 'accel'], required=True)
    parser.add_argument('--chips', type=int, choices=[4, 8], required=True)
    parser.add_argument('--device-count', type=int, required=True)
    parser.add_argument('--lock', required=True)
    parser.add_argument('--deadline', type=float, default=None)
    args = parser.parse_args()
    deadline = args.deadline or time.time() + 300
    if args.zone not in CAPSULE_ZONES | {'us-central2-b'}:
        raise RuntimeError('unvalidated cloud zone')
    request = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',
                                     headers={'Metadata-Flavor': 'Google'})
    with urllib.request.urlopen(request, timeout=10) as response:
        if response.read().decode().rsplit('/', 1)[-1] != args.zone:
            raise RuntimeError('cloud zone mismatch')
    # This context stays alive through model loading, generation and finalizing.
    # It also fences new installation attempts while this worker uses libraries.
    preparation_guard=runtime_preparation_guard()
    preparation_guard.__enter__()
    lock = local(args.lock)
    lock.parent.mkdir(parents=True, exist_ok=True)
    held = lock.open('a')
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    directory = Path('/dev/vfio') if args.device_family == 'vfio' else Path('/dev')
    devices = [str(p) for p in directory.iterdir()
               if (p.name.isdecimal() if args.device_family == 'vfio' else re.fullmatch('accel[0-9]+', p.name))]
    expected_devices = args.device_count
    if expected_devices not in (4, 8):
        raise RuntimeError('unvalidated device topology')
    if len(devices) != expected_devices:
        raise RuntimeError('unexpected local accelerator device count')
    require_device_idle(args.device_family, args.device_count)
    print('BOOTSTRAP_READY ' + canonical(dict(identity(), external_run_id=args.run_id)), flush=True)
    path = local(args.config)
    while not path.exists():
        if time.time() > deadline:
            raise RuntimeError('bootstrap registration deadline exceeded')
        time.sleep(1)
    mode = path.stat()
    if not stat.S_ISREG(mode.st_mode) or stat.S_IMODE(mode.st_mode) != 0o600 or mode.st_uid != os.getuid():
        raise RuntimeError('worker config must be owner-owned regular mode600')
    config = json.loads(path.read_text())
    if (config['external_run_id'] != args.run_id or config['chips'] != args.chips
            or config['zone'] != args.zone or config['producer_identity']['pid'] != os.getpid()
            or str(config['producer_identity']['pid_start_ticks']) != identity()['start_ticks']
            or config['producer_identity']['boot_id'] != identity()['boot_id']):
        raise RuntimeError('worker config process identity mismatch')
    local(config['work_dir'])
    local(config['manifest_path'])
    session = Session(config)
    redirect_runtime_logs(session.work)
    heartbeat = threading.Thread(target=session.heartbeat, daemon=True)
    heartbeat.start()
    try:
        return load_runtime(config, session)
    finally:
        session.closed.set()
        preparation_guard.__exit__(None,None,None)


if __name__ == '__main__':
    raise SystemExit(main())
