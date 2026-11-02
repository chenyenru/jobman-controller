import json,os,re,subprocess
from pathlib import Path
EXPERIMENT="gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916"


def local_tree(path):
    path = Path(path).absolute()
    if path.is_symlink():
        raise ValueError('Checkpoint root is a symlink')
    resolved = path.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError('Checkpoint root must be a directory')
    filesystem = subprocess.check_output(
        ['findmnt', '-n', '-o', 'FSTYPE', '-T', str(resolved)], text=True).strip()
    if filesystem not in {'ext4', 'xfs', 'btrfs', 'tmpfs', 'overlay'}:
        raise ValueError('Checkpoint enumeration requires a known local filesystem: ' + filesystem)
    return resolved

def atomic(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        json.dump(data, stream, sort_keys=True)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)

def validate_binding(attempt, evidence, env):
    identity=attempt['identity']
    if (attempt.get('experiment_id')!=EXPERIMENT or not re.fullmatch(r'[a-f0-9]{32}',attempt.get('run_id',''))
            or identity.get('zone')!='europe-west4-a' or identity.get('project')!='vision-mix'
            or identity.get('accelerator')!='v6e-16' or not attempt.get('cloud_node_id')
            or not attempt.get('cloud_create_time')):
        raise ValueError('Invalid exact SFT attempt')
    for key in ('run_id','resource_id','cloud_node_id','cloud_create_time'):
        if not attempt.get(key) or evidence.get(key)!=attempt[key]:
            raise ValueError('Launch evidence is not bound to this physical claim: '+key)
    if evidence.get('identity')!=identity:
        raise ValueError('Launch identity changed')
    if identity.get('tpu_name')!=env.get('TPU_NAME') or env.get('EXPECTED_TPU')!=env.get('TPU_NAME'):
        raise ValueError('Worker TPU identity mismatch')
    if env.get('TPU_ZONE')!='europe-west4-a' or env.get('TPU_WORKER_COUNT')!='4':
        raise ValueError('Worker topology mismatch')
    step=env.get('COT_EXPECTED_RESTORE_STEP','0')
    if step not in ('0','1','2') or attempt.get('restore_step')!=int(step):
        raise ValueError('Attempt restore phase changed')
    return int(step)
