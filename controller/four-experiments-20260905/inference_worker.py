"""Standard-library, local-disk-only worker protocol for OLMo external recovery.

Invoked over SSH; no bucket clients or bucket paths are accepted. Source is
sent inline for probes, so observing an existing evaluator changes no files.
"""
import base64
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import time
import urllib.request

ROOT = Path('/home/rebecca/four-experiments-20260905/olmo')
PRIOR = Path('/home/rebecca/olmo3-base-tailsft-olmes-20260901')
PYTHON = Path('/home/rebecca/.venvs/posttraining8k-sft/bin/python')
REVISIONS = {20:'3fe7c5882eb3b978b1b1fae021a1f8a0186e5654',40:'1dae65b0c77415649320b8e1cef1f1adc8173cac'}
LOCAL_FS = {'ext4','xfs','btrfs'}


def local(path):
    path = Path(path).resolve()
    parent = path
    while not parent.exists():
        parent = parent.parent
    fs = subprocess.check_output(['findmnt','-T',str(parent),'-n','-o','FSTYPE'],text=True).strip()
    if fs not in LOCAL_FS:
        raise RuntimeError('non-local filesystem refused: '+str(path))
    return path


def guard(zone):
    if zone != 'us-east5-b':
        raise RuntimeError('this runtime is validated only on us-east5-b v6e-8')
    req = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',
                                 headers={'Metadata-Flavor':'Google'})
    with urllib.request.urlopen(req, timeout=10) as r:
        if r.read().decode().rsplit('/',1)[-1] != zone:
            raise RuntimeError('compute region/zone mismatch')
    local(ROOT)


def tail(path):
    try:
        with local(path).open('rb') as f:
            f.seek(0,2)
            f.seek(max(0,f.tell()-262144))
            return f.read().decode(errors='replace')
    except FileNotFoundError:
        return ''


def checkpoint_manifest(manifest, step):
    identity = manifest.get('checkpoint_identity',{})
    if (manifest.get('version') != 2 or manifest.get('request_count') != 3840
        or identity.get('model_revision') != REVISIONS[step]
        or type(identity.get('generation_seed')) is not int or identity['generation_seed'] != 0
        or identity.get('olmo3_fp32_rmsnorm_compatibility_patch') != 'easydel-0.3-olmo3-rmsnorm-fp32-20260818-v1'):
        raise RuntimeError('checkpoint protocol identity mismatch')
    chunks, hashes = manifest['chunks'], manifest['request_sha256']
    indices = [i for chunk in chunks for i in chunk]
    if (len(hashes) != 3840 or any(not isinstance(h,str) or not re.fullmatch('[0-9a-f]{64}',h) for h in hashes)
        or len(indices) != 3840 or any(type(i) is not int for i in indices)
        or sorted(indices) != list(range(3840)) or any(not c or len(c)>8 for c in chunks)):
        raise RuntimeError('invalid checkpoint chunk manifest')
    canonical = json.dumps(manifest,sort_keys=True,separators=(',',':'),ensure_ascii=False)
    return 'generation-'+hashlib.sha256(canonical.encode()).hexdigest()[:24]


def validate_chunk(data, manifest, number):
    rows = [json.loads(line) for line in data.decode().splitlines()]
    expected = manifest['chunks'][number]
    indices = [r['index'] for r in rows]
    if (any(type(i) is not int for i in indices) or sorted(indices) != sorted(expected)
        or any(r['request_sha256'] != manifest['request_sha256'][r['index']]
               or not isinstance(r['response'],dict) for r in rows)):
        raise RuntimeError('prediction chunk identity/count mismatch')


def process_state(step, token=None):
    processes = []
    # /proc is kernel-local, never a mounted object store.
    for p in Path('/proc').iterdir():
        if not p.name.isdecimal():
            continue
        try:
            args = (p/'cmdline').read_bytes().decode().split('\0')
            env = (p/'environ').read_bytes().decode().split('\0')
            stat = (p/'stat').read_text().rsplit(')',1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            # Processes of other users are checked separately with fuser.
            continue
        if stat[0] == 'Z':
            continue
        own = (f'EVAL_WORK={ROOT}/step-{step}' in env
               and any(a.endswith('/run_checkpoint.py') or a.endswith('/prefetch_model.py') for a in args))
        wrapper = token and (any(a == f'jobman-external-{token}' for a in args)
                             or f'JOBMAN_EXTERNAL_TOKEN={token}' in env)
        if own or wrapper:
            kind = ('evaluator' if own and any(a.endswith('/run_checkpoint.py') for a in args)
                    else 'model-download' if own else 'launcher')
            processes.append({'pid':int(p.name),'start_ticks':stat[19],'kind':kind})
    return processes


def locked(path):
    path = local(path)
    if not path.exists():
        return False
    with path.open('rb') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def device_idle():
    return device_pids('vfio', 8) == []


def device_pids(family, expected):
    """Read exact device ownership; never hide an unclassified fuser failure.

    Root fuser can fail to stat unrelated descriptors on user-owned GCSFuse.
    Only stable kernel-proven nodev GCSFuse descriptors on another filesystem
    are excluded, using snapshots surrounding a fresh second fuser invocation.
    Neither the denied paths nor bucket mounts are dereferenced or listed.
    Everything is nested so getsource(device_pids) remains remotely deployable.
    """
    import json

    kernel_source = r'''
import json,os,re,stat,sys
from pathlib import Path
q=json.loads(sys.argv[1])
targets=[]
for name in q['paths']:
    assert re.fullmatch(r'/dev/(?:vfio/[0-9]+|accel[0-9]+)',name)
    value=os.stat(name)
    assert stat.S_ISCHR(value.st_mode)
    targets.append(dict(path=name,dev=f'{os.major(value.st_dev)}:{os.minor(value.st_dev)}',
                        ino=value.st_ino,rdev=value.st_rdev))
fds=[]
for pid,fd in q['warnings']:
    assert type(pid) is int and pid>1 and type(fd) is int and fd>=0
    proc=Path('/proc')/str(pid)
    def ticks():return (proc/'stat').read_text().rsplit(')',1)[1].split()[19]
    def fdinfo():
        fields={key.strip():value.strip() for key,value in
                (line.split(':',1) for line in (proc/'fdinfo'/str(fd)).read_text().splitlines())}
        assert fields['mnt_id'].isdigit() and fields['ino'].isdigit()
        return int(fields['mnt_id']),int(fields['ino'])
    before=ticks();namespace=os.readlink(proc/'ns/mnt');mount_id,inode=fdinfo()
    rows=[line.split() for line in (proc/'mountinfo').read_text().splitlines()
          if line.split()[0]==str(mount_id)]
    assert len(rows)==1
    mount=rows[0];separator=mount.index('-')
    assert re.fullmatch(r'[0-9]+:[0-9]+',mount[2])
    value=dict(pid=pid,fd=fd,start_ticks=before,namespace=namespace,mount_id=mount_id,
               ino=inode,dev=mount[2],mount_options=sorted(mount[5].split(',')),
               filesystem=mount[separator+1])
    assert ticks()==before and os.readlink(proc/'ns/mnt')==namespace and fdinfo()==(mount_id,inode)
    fds.append(value)
print(json.dumps(dict(targets=targets,fds=fds),sort_keys=True))
'''

    def owners(result):
        if result.returncode == 0 and re.fullmatch(r'(?:\s*\d+)+\s*', result.stdout):
            return sorted(set(map(int, result.stdout.split())))
        return None

    def warnings(result):
        if result.returncode != 1 or result.stdout.strip() or not result.stderr.strip():
            return None
        found = []
        for line in result.stderr.splitlines():
            match = re.fullmatch(r'Cannot stat file /proc/([0-9]+)/fd/([0-9]+): Permission denied', line)
            if not match:
                return None
            found.append(tuple(map(int, match.groups())))
        return sorted(set(found)) if 0 < len(found) <= 32 else None

    def snapshot(paths, denied):
        result = subprocess.run(['sudo', '-n', 'python3', '-c', kernel_source,
                                 json.dumps(dict(paths=paths, warnings=denied))],
                                capture_output=True, text=True, timeout=15)
        if result.returncode or result.stderr.strip() or len(result.stdout) > 65536:
            return None
        value = json.loads(result.stdout)
        targets, fds = value['targets'], value['fds']
        if [item['path'] for item in targets] != paths or len(fds) != len(denied):
            return None
        target_devices = {item['dev'] for item in targets}
        target_objects = {(item['dev'], item['ino']) for item in targets}
        if [(item['pid'], item['fd']) for item in fds] != denied:
            return None
        for item in fds:
            # A different nodev GCSFuse filesystem cannot supply any of these
            # host VFIO/accel device nodes. Merely differing path strings or
            # dismissing all Permission denied output would not establish this.
            if (item['filesystem'] != 'fuse.gcsfuse' or 'nodev' not in item['mount_options']
                    or item['dev'] in target_devices or (item['dev'], item['ino']) in target_objects
                    or type(item['ino']) is not int or item['ino'] <= 0
                    or not str(item['start_ticks']).isdigit()):
                return None
        return value

    directory = Path('/dev/vfio') if family == 'vfio' else Path('/dev')
    try:
        paths = sorted(str(p) for p in directory.iterdir()
                 if (p.name.isdecimal() if family == 'vfio' else re.fullmatch(r'accel[0-9]+', p.name)))
        if len(paths) != expected:
            return None
        result = subprocess.run(['sudo', '-n', 'fuser', *paths], capture_output=True, text=True, timeout=10)
        if result.returncode == 1 and not result.stdout.strip() and not result.stderr.strip():
            return []
        occupied = owners(result)
        if occupied is not None:
            return occupied
        denied = warnings(result)
        if denied is None:
            return None
        before = snapshot(paths, denied)
        if before is None:
            return None
        repeated = subprocess.run(['sudo', '-n', 'fuser', *paths], capture_output=True, text=True, timeout=10)
        occupied = owners(repeated)
        if occupied is not None:
            return occupied
        if warnings(repeated) != denied:
            return None
        after = snapshot(paths, denied)
        if after is not None and before == after:
            return []
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError):
        pass
    return None


def process_owns_device(processes, pids):
    if pids is None:
        return None
    for process in processes:
        if process['pid'] not in pids:
            continue
        try:
            stat = (Path('/proc')/str(process['pid'])/'stat').read_text().rsplit(')', 1)[1].split()
            if stat[0] != 'Z' and stat[19] == process['start_ticks']:
                return True
        except (OSError, IndexError):
            pass
    return False


def final_manifest(step):
    path = local(ROOT/f'step-{step}'/'outputs-corrected/seed-0/finalize/protocol-manifest.json')
    if not path.exists():
        return None
    manifest = json.loads(path.read_text())
    expected = dict(complete=True,checkpoint_step=step,seed=0,
        model=f'dureduck/Olmo-3-7B-PostTraining8K-SFT-step-{step}',model_revision=REVISIONS[step],
        protocol=f'olmo3-posttraining8k-step{step}-aime2225-tailsft-v1',
        aime_dataset_revision='73e1eba765ad5847cdb5d1e2e7aaf7b22b585798',
        olmes_revision='5a51f502d463b8cdc4a2dcad7d7096c41ff1197e',request_count=3840,sample_count=120)
    if not all(type(manifest.get(k)) is type(v) and manifest.get(k)==v for k,v in expected.items()):
        raise RuntimeError('final protocol mismatch')
    return manifest


def probe(step, token=None, runtime_sha256=None):
    work = ROOT/f'step-{step}'
    processes = process_state(step, token)
    own_lock = locked(work/'launch.lock')
    other_lock = locked(ROOT/'external-recovery.lock')
    busy = own_lock or other_lock
    final = final_manifest(step)
    log = tail(work/'logs/seed-0-corrected.log')
    saved = re.findall(r'(?:to|from) (\S+)/predictions-\d{6}\.jsonl',log)
    manifest, generation, generated_count = None, None, None
    if saved:
        path = local(saved[-1])
        if path.parent != local(work/'checkpoints-corrected/seed-0'):
            raise RuntimeError('checkpoint escaped allowed root')
        manifest = json.loads((path/'manifest.json').read_text())
        generation = checkpoint_manifest(manifest,step)
        if generation != path.name:
            raise RuntimeError('checkpoint generation digest mismatch')
        generated_count = sum(len(indices) for i,indices in enumerate(manifest['chunks'])
                              if local(path/f'predictions-{i:06d}.jsonl').is_file())
    prepared = all(local(p).is_file() for p in [PYTHON,PRIOR/'code/workflow/run.py',PRIOR/'code/repo/eval/engine.py',PRIOR/'code/olmes/REVISION'])
    if prepared:
        prepared = (PRIOR/'code/olmes/REVISION').read_text().strip() == '5a51f502d463b8cdc4a2dcad7d7096c41ff1197e'
    fingerprint = None
    if prepared:
        paths = [PRIOR/'code/workflow/run.py',PRIOR/'code/workflow/task_configs.py',
                 PRIOR/'code/repo/eval/engine.py',PRIOR/'code/repo/eval/backend.py']
        fingerprint = hashlib.sha256(b''.join(local(p).read_bytes() for p in paths)).hexdigest()
    runtime_installed=False
    if runtime_sha256 is not None:
        if not re.fullmatch('[0-9a-f]{64}',runtime_sha256):
            raise RuntimeError('invalid runtime checksum')
        receipt=local(ROOT/('runtime-installed-'+runtime_sha256+'.json'))
        if receipt.is_file():
            import platform
            runtime_installed=json.loads(receipt.read_text())=={
                'os_release':Path('/etc/os-release').read_text(),'architecture':platform.machine()}
    users = device_pids('vfio', 8)
    return dict(state='SUCCEEDED' if final else ('RUNNING' if processes or own_lock else ('UNKNOWN' if other_lock else 'ABSENT')),
                phase=('completed' if final else 'evaluation-process-running'
                       if any(p['kind']=='evaluator' for p in processes) else 'downloading-public-hf-checkpoint'
                       if any(p['kind']=='model-download' for p in processes) else 'external-launcher-active'),
                processes=processes,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                device_pids=users,assigned_work_active=process_owns_device([p for p in processes if p['kind']=='evaluator'],users),
                manifest=manifest,generation=generation,generated_count=generated_count,
                final=final,prepared=prepared,runtime_fingerprint=fingerprint,
                runtime_installed=runtime_installed,
                idle=False if processes or busy else device_idle(),observed_at=time.time())


def export(step, generation, numbers):
    if not re.fullmatch('generation-[0-9a-f]{24}',generation) or len(numbers)>32:
        raise RuntimeError('invalid export request')
    root = local(ROOT/f'step-{step}'/'checkpoints-corrected/seed-0'/generation)
    manifest = json.loads((root/'manifest.json').read_text())
    if checkpoint_manifest(manifest,step) != generation:
        raise RuntimeError('generation mismatch')
    result = {}
    for number in numbers:
        if type(number) is not int or not 0 <= number < len(manifest['chunks']):
            raise RuntimeError('invalid chunk number')
        path = local(root/f'predictions-{number:06d}.jsonl')
        if not path.exists():
            continue
        if path.stat().st_size > 16*1024*1024:
            raise RuntimeError('oversize chunk')
        data = path.read_bytes()
        validate_chunk(data,manifest,number)
        result[str(number)] = base64.b64encode(data).decode()
    return result


def immutable(path, data):
    path = local(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError('refusing to replace existing artifact: '+str(path))
        return
    # Staging is private to the globally locked recovery attempt. Atomic link
    # publication ensures a crash cannot leave a half-written final filename.
    import tempfile
    fd, name = tempfile.mkstemp(prefix='.publish-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.link(name,path)
        directory = os.open(path.parent,os.O_DIRECTORY)
        try: os.fsync(directory)
        finally: os.close(directory)
    finally:
        os.unlink(name)


def execute(request):
    """Own the node lock throughout restore, download, and inference."""
    step, token = request['step'], request['token']
    if not re.fullmatch('[0-9a-f]{32}',token):
        raise RuntimeError('invalid claim token')
    lock = local(ROOT/'external-recovery.lock')
    lock.parent.mkdir(parents=True,exist_ok=True)
    with contextlib.ExitStack() as stack:
        held = stack.enter_context(lock.open('a'))
        fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if time.time() > request['deadline']:
            raise RuntimeError('expired launch authorization')
        step_lock = local(ROOT/f'step-{step}'/'launch.lock')
        step_lock.parent.mkdir(parents=True,exist_ok=True)
        step_held = stack.enter_context(step_lock.open('a'))
        fcntl.flock(step_held,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if process_state(step) or not device_idle():
            raise RuntimeError('occupied TPU; no process stopped')
        archive = local(ROOT/('incoming-'+token+'.tar'))
        if hashlib.sha256(archive.read_bytes()).hexdigest() != request['sha256']:
            raise RuntimeError('launch archive checksum mismatch')
        attempt = ROOT/'external-attempts'/token
        payload = {}
        with tarfile.open(archive,'r:') as tar:
            for member in tar.getmembers():
                if (not member.isfile() or member.name in payload or member.size>16*1024*1024
                    or '..' in Path(member.name).parts or Path(member.name).is_absolute()):
                    raise RuntimeError('unsafe launch archive')
                payload[member.name] = tar.extractfile(member).read()
        for name in payload:
            if name in {'run_checkpoint.py','prefetch_model.py','launch.sh','inference_worker.py','inference_runtime.py'}:
                continue
            if not re.fullmatch(r'resume/generation-[0-9a-f]{24}/(manifest.json|predictions-\d{6}.jsonl)',name):
                raise RuntimeError('unexpected launch payload')
        manifests = {name.split('/')[1]:json.loads(data) for name,data in payload.items()
                     if name.startswith('resume/') and name.endswith('/manifest.json')}
        for gen, manifest in manifests.items():
            if checkpoint_manifest(manifest,step) != gen:
                raise RuntimeError('resume identity mismatch')
        for name,data in payload.items():
            if name.startswith('resume/'):
                _,gen,file = name.split('/')
                if file != 'manifest.json':
                    validate_chunk(data,manifests[gen],int(file[12:18]))
                immutable(ROOT/f'step-{step}'/'checkpoints-corrected/seed-0'/gen/file,data)
            else:
                immutable(attempt/name,data)
        if request.get('runtime_sha256'):
            from inference_runtime import install
            install(ROOT/('incoming-runtime-'+token+'.tar.gz'),request['runtime_sha256'])
        expected_runtime = request.get('runtime_fingerprint')
        if expected_runtime and probe(step).get('runtime_fingerprint')!=expected_runtime:
            raise RuntimeError('replacement inference runtime differs from verified source')
        code = local(attempt/'code')
        if code.exists():
            if code != local(PRIOR/'code'):
                raise RuntimeError('unexpected attempt source link')
        else:
            (attempt/'code').symlink_to(local(PRIOR/'code'),target_is_directory=True)
        env = dict(os.environ, JOBMAN_EXTERNAL_TOKEN=token)
        result = subprocess.run(['bash',str(attempt/'launch.sh'),str(step),REVISIONS[step]],env=env,
                                pass_fds=(held.fileno(),step_held.fileno()))
        immutable(attempt/'exit.json',json.dumps({'exit_code':result.returncode,'ended_at':time.time()}).encode())
        return {'exit_code':result.returncode}


def launch(request):
    step, token = request['step'], request['token']
    if not re.fullmatch('[0-9a-f]{32}',token) or not time.time() <= request['deadline'] <= time.time()+301:
        raise RuntimeError('invalid launch authorization')
    status = probe(step)
    if (not status['prepared'] and not request.get('runtime_sha256')) or not status['idle'] or status['state'] != 'ABSENT':
        raise RuntimeError('runtime not prepared or TPU occupied')
    archive = local(ROOT/('incoming-'+token+'.tar'))
    if hashlib.sha256(archive.read_bytes()).hexdigest() != request['sha256']:
        raise RuntimeError('launch archive checksum mismatch')
    with tarfile.open(archive,'r:') as tar:
        member = tar.getmember('inference_worker.py')
        if not member.isfile() or member.size>128*1024:
            raise RuntimeError('invalid worker entry')
        source = tar.extractfile(member).read()
    attempt = ROOT/'external-attempts'/token
    immutable(attempt/'inference_worker.py',source)
    # A duplicate call never issues a second launch. Ambiguous/crashed launch
    # receipts require observation and fenced reassignment, not blind retry.
    receipt = local(attempt/'launch-issued.json')
    with receipt.open('x') as f:
        json.dump({'token':token,'issued_at':time.time()},f); f.flush(); os.fsync(f.fileno())
    request = dict(request,action='execute')
    command = 'exec python3 '+shlex.quote(str(attempt/'inference_worker.py'))+' '+shlex.quote(json.dumps(request))
    with (attempt/'launcher.log').open('ab') as log:
        process = subprocess.Popen(['bash','-c',command,'jobman-external-'+token],
            stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,
            env=dict(os.environ,JOBMAN_EXTERNAL_TOKEN=token))
    return {'launched_pid':process.pid,'token':token}


def main(request):
    step = request['step']
    if type(step) is not int or step not in REVISIONS:
        raise RuntimeError('unsupported step')
    guard(request['zone'])
    action = request['action']
    if action == 'probe':
        return probe(step, request.get('token'),request.get('runtime_sha256'))
    if action == 'stage':
        status=probe(step)
        if not status['idle'] or status['state']!='ABSENT':
            raise RuntimeError('occupied staging target')
        ROOT.mkdir(parents=True,exist_ok=True)
        return {'staging_root':str(ROOT)}
    if action == 'export':
        return export(step,request['generation'],request['numbers'])
    if action == 'final':
        if final_manifest(step) is None:
            raise RuntimeError('no final manifest')
        root = ROOT/f'step-{step}'/'outputs-corrected/seed-0/finalize'
        return {name:base64.b64encode(local(root/name).read_bytes()).decode()
                for name in ('protocol-manifest.json','metrics.json','metrics-all.jsonl')}
    if action == 'launch':
        return launch(request)
    if action == 'execute':
        return execute(request)
    raise RuntimeError('unknown read protocol action')


if __name__ == '__main__':
    print(json.dumps(main(json.loads(sys.argv[1]))))
