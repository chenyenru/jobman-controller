"""Eight independent local-chip workers for one explicitly separate AIME replica.

No GCS clients or mounts. Models come from pinned public Hugging Face commits;
software and retained predictions use verified local disks over SSH.
"""
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
import urllib.request

import inference_worker as common

ROOT = Path('/home/rebecca/four-experiments-20260905/olmo-asia-v6e32')
ZONE = 'asia-northeast1-b'
CAPSULE_SHA = '6a91f934dfb8256d81b8ed09578d5621d45d6ea358b61c3f90b30272e22622b9'
SHARDS = 8


def root(step):
    assert step in (20, 40)
    return common.local(ROOT / f'step-{step}')


def guard():
    request = urllib.request.Request(
        'http://metadata.google.internal/computeMetadata/v1/instance/zone',
        headers={'Metadata-Flavor': 'Google'})
    with urllib.request.urlopen(request, timeout=10) as response:
        assert response.read().decode().rsplit('/', 1)[-1] == ZONE
    common.local(ROOT)


def manifest_identity(manifest, step):
    generation = common.checkpoint_manifest(manifest, step)
    identity = manifest['checkpoint_identity']
    if (identity.get('generation_shard_count') != SHARDS
            or identity.get('axis_dims') != [4, 1, 1, 1, 1]
            or identity.get('model') != str(root(step) / 'olmo3-runtime-model')):
        raise RuntimeError('Asia partition/topology/model-path identity mismatch')
    return generation


def processes(token):
    assert re.fullmatch('[0-9a-f]{32}', token)
    result = []
    for path in Path('/proc').iterdir():
        if not path.name.isdecimal():
            continue
        try:
            env = (path / 'environ').read_bytes().split(b'\0')
            stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        except (OSError, ProcessLookupError):
            continue
        if stat[0] != 'Z' and ('JOBMAN_ASIA_TOKEN=' + token).encode() in env:
            result.append(dict(pid=int(path.name), start_ticks=stat[19]))
    return result


def generation(step):
    directory = root(step)
    log = directory / 'evaluation.log'
    tail = common.tail(log)
    matches = re.findall(r'(?:to|from) (\S+)/predictions-[0-9]{6}\.jsonl', tail)
    index = directory / 'generation-index.json'
    # The source of this index is a bounded local log, not a directory scan.
    if matches:
        path = common.local(matches[-1])
        assert path.parent == directory / 'checkpoints-corrected/seed-0'
        manifest = json.loads(common.local(path / 'manifest.json').read_text())
        name = manifest_identity(manifest, step)
        assert path.name == name
        if not index.exists():
            common.immutable(index, json.dumps({'generation': name}).encode())
        else:
            assert json.loads(index.read_text())['generation'] == name
    elif index.is_file():
        name = json.loads(index.read_text())['generation']
        assert re.fullmatch('generation-[0-9a-f]{24}', name)
        path = directory / 'checkpoints-corrected/seed-0' / name
        manifest = json.loads(common.local(path / 'manifest.json').read_text())
        assert manifest_identity(manifest, step) == name
    else:
        return None, None, []
    available = [i for i in range(len(manifest['chunks']))
                 if common.local(path / f'predictions-{i:06d}.jsonl').is_file()]
    return manifest, name, available


def probe(step, token, index):
    guard()
    work = root(step)
    observed = time.time()
    owners = common.device_pids('vfio', 4)
    actors = processes(token)
    manifest, name, available = generation(step)
    phase_path = work / ('phase-' + token + '.json')
    phase = json.loads(phase_path.read_text()) if phase_path.is_file() else {}
    final_path = work / 'outputs-corrected/seed-0/finalize/protocol-manifest.json'
    final = json.loads(common.local(final_path).read_text()) if final_path.is_file() else None
    if final:
        expected = dict(complete=True, checkpoint_step=step, seed=0, request_count=3840,
                        sample_count=120, model_revision=common.REVISIONS[step],
                        canonical_progress=False, run_kind='hardware-replica',
                        accelerator='v6e-32', zone=ZONE, external_claim_token=token,
                        generation_shard_count=8)
        assert all(type(final.get(k)) is type(v) and final[k] == v for k, v in expected.items())
    lock = common.locked(ROOT / 'device.lock')
    return dict(worker=index, observed_at=observed, processes=actors,
                device_pids=owners, assigned_work_active=common.process_owns_device(actors, owners),
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                idle=owners == [] and not lock, lock_busy=lock,
                manifest=manifest, generation=name, available=available, final=final,
                phase=phase.get('phase'), error=phase.get('error'))


def export(step, name, numbers):
    guard()
    assert re.fullmatch('generation-[0-9a-f]{24}', name) and len(numbers) <= 32
    directory = root(step) / 'checkpoints-corrected/seed-0' / name
    manifest = json.loads(common.local(directory / 'manifest.json').read_text())
    assert manifest_identity(manifest, step) == name
    import base64
    result = {}
    size = 0
    for number in numbers:
        assert type(number) is int and 0 <= number < len(manifest['chunks'])
        path = common.local(directory / f'predictions-{number:06d}.jsonl')
        if not path.is_file():
            continue
        assert path.stat().st_size <= 16 * 1024**2
        data = path.read_bytes()
        common.validate_chunk(data, manifest, number)
        size += len(data)
        if size > 32 * 1024**2:
            break
        result[str(number)] = base64.b64encode(data).decode()
    return result


def restore(step, bundle, checksum):
    bundle = common.local(bundle)
    from inference_runtime import digest
    assert digest(bundle) == checksum
    with tarfile.open(bundle, 'r:') as archive:
        members = archive.getmembers()
        assert len({m.name for m in members}) == len(members)
        for member in members:
            assert member.isfile() and member.size <= 16 * 1024**2
            assert re.fullmatch(r'generation-[0-9a-f]{24}/(?:manifest.json|predictions-[0-9]{6}.jsonl)', member.name)
        for member in members:
            common.immutable(root(step) / 'checkpoints-corrected/seed-0' / member.name,
                             archive.extractfile(member).read())
            if member.name.endswith('/manifest.json'):
                manifest = json.loads(archive.extractfile(member).read())
                name = manifest_identity(manifest, step)
                assert name == member.name.split('/')[0]
                common.immutable(root(step) / 'generation-index.json',
                                 json.dumps({'generation': name}).encode())


def evaluate(step, token, index, mode):
    """Reuse the pinned benchmark, changing only replica partition/topology."""
    work = root(step)
    prior = common.PRIOR
    for name in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'JAX_COORDINATOR_ADDRESS',
                 'JAX_PROCESS_ID', 'JAX_PROCESS_COUNT', 'TPU_PROCESS_BOUNDS',
                 'TPU_CHIPS_PER_PROCESS_BOUNDS', 'TPU_VISIBLE_CHIPS', 'RAY_ADDRESS'):
        os.environ.pop(name, None)
    os.environ.update(MODEL_STEP=str(step), MODEL_REPO=f'dureduck/Olmo-3-7B-PostTraining8K-SFT-step-{step}',
        MODEL_REVISION=common.REVISIONS[step], EVAL_WORK=str(work), EXPECTED_LOCAL_CHIPS='4',
        ENABLE_DISTRIBUTED_INIT='0', JAX_PLATFORMS='tpu', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
        TOKENIZERS_PARALLELISM='false', HF_HOME=str(work / 'hf-runtime'),
        JAX_COMPILATION_CACHE_DIR=str(work / 'jax-cache'))
    for path in (prior / 'code/repo', prior / 'code/olmes', prior / 'runtime',
                 prior / 'venv/lib/python3.12/site-packages', prior / 'code/workflow'):
        sys.path.insert(0, str(path))
    source = Path(__file__).parent / 'run_checkpoint.py'
    tree = ast.parse(source.read_text())
    assert isinstance(tree.body[-1], ast.Raise) and ast.unparse(tree.body[-1]) == 'raise SystemExit(base.main())'
    tree.body.pop()
    ns = {'__file__': str(source), '__name__': 'asia_replica'}
    exec(compile(tree, str(source), 'exec'), ns)
    base = ns['base']
    base.SHARD_COUNT = SHARDS
    original = base._config

    def config(args):
        value = original(args)
        assert value['axis_dims'] == [4, 1, 1, 1, 1] and value['generation_seed'] == 0
        assert value['limit'] is None and value['generation_checkpoint_shard_count'] == SHARDS
        assert value['generation_shard_count'] == (SHARDS if mode == 'shard' else 1)
        value['run_id'] = f'olmo3-step{step}-aime2225-seed0-asia-v6e32-replica'
        return value

    base._config = config
    original_validate = base._validate_final_output

    def validate(value):
        result = original_validate(value)
        result.update(canonical_progress=False, run_kind='hardware-replica', accelerator='v6e-32',
                      zone=ZONE, generation_shard_count=SHARDS, external_claim_token=token)
        target = Path(value['local_output_dir']) / 'protocol-manifest.json'
        target.write_text(json.dumps(result, sort_keys=True))
        return result

    base._validate_final_output = validate
    if mode == 'finalize':
        manifest, _, available = generation(step)
        assert manifest is not None and len(available) == len(manifest['chunks']), 'finalizer requires every retained chunk'
    sys.argv = ['asia-replica', mode, '--seed', '0', '--shard-index', str(index), '--work', str(work),
                '--repo-root', str(prior / 'code/repo'), '--olmes-dir', str(prior / 'code/olmes'),
                '--model-path', str(ns['runtime_model'])]
    return base.main()


def launch(step, token, index, deadline, mode, bundle, checksum):
    assert re.fullmatch('[0-9a-f]{32}', token) and 0 <= index < SHARDS
    assert mode in {'shard', 'finalize'} and (mode != 'finalize' or index == 0)
    assert time.time() <= deadline, 'dispatch deadline expired'
    guard()
    work = root(step)
    work.mkdir(parents=True, exist_ok=True)
    held = common.local(ROOT / 'device.lock').open('a')
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert common.device_pids('vfio', 4) == [], 'TPU occupied or ownership unknown; no process stopped'
    phase_path = work / ('phase-' + token + '.json')

    def phase(value, **extra):
        phase_path.write_text(json.dumps(dict(phase=value, observed_at=time.time(), **extra)))

    try:
        capsule = common.local(ROOT / ('capsule-' + CAPSULE_SHA + '.tar.gz'))
        phase('preparing-runtime')
        # The remotely visible, fenced wrapper waits for the controller's exact
        # immutable software object. No mounted-prefix polls or late launch.
        expires = time.time() + 1800
        while not capsule.is_file():
            assert time.time() < expires, 'software staging timeout'
            time.sleep(5)
        from inference_runtime import install
        install(capsule, CAPSULE_SHA)
        restore(step, bundle, checksum)
        phase('downloading-public-hf-model')
        command = [str(common.PYTHON), str(Path(__file__).parent / 'prefetch_model.py'),
                   '--repo', f'dureduck/Olmo-3-7B-PostTraining8K-SFT-step-{step}',
                   '--revision', common.REVISIONS[step], '--step', str(step), '--root', str(work)]
        env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
        env.pop('HF_TOKEN', None); env.pop('HUGGING_FACE_HUB_TOKEN', None)
        subprocess.run(command, env=env, check=True)
        phase('replica-finalizing' if mode == 'finalize' else 'replica-inference')
        # Run inside the pinned interpreter, preserving this wrapper's lock.
        subprocess.run([str(common.PYTHON), '-u', str(Path(__file__)), 'evaluate',
                        str(step), token, str(index), mode], check=True)
        phase('replica-complete' if mode == 'finalize' else 'worker-generation-complete')
    except Exception as exc:
        phase('failed', error=str(exc)[-1200:])
        raise


if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'launch':
        launch(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), float(sys.argv[5]),
               sys.argv[6], sys.argv[7], sys.argv[8])
    elif action == 'evaluate':
        raise SystemExit(evaluate(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]))
    elif action == 'request':
        request = json.loads(sys.argv[2])
        if request['action'] == 'probe':
            result = probe(request['step'], request['token'], request['worker'])
        elif request['action'] == 'export':
            result = export(request['step'], request['generation'], request['numbers'])
        else:
            raise ValueError('unknown worker request')
        print(json.dumps(result, separators=(',', ':')))
