"""Stage and start one seed-0 evaluator per checkpoint on existing East TPUs."""
from pathlib import Path
import hashlib
import shlex
import subprocess
import urllib.request

ROOT = Path(__file__).parent / 'olmo'
REMOTE = '/home/rebecca/four-experiments-20260905/olmo'
TARGETS = [
    ('rebecca-jobman-olmo3-v6e8-retry4-east5b-20260826-3', 20,
     '3fe7c5882eb3b978b1b1fae021a1f8a0186e5654'),
    ('rebecca-jobman-olmo3-v6e8-retry4-east5b-20260826-1', 40,
     '1dae65b0c77415649320b8e1cef1f1adc8173cac'),
]

def main():
    req = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',
                                 headers={'Metadata-Flavor': 'Google'})
    with urllib.request.urlopen(req, timeout=10) as response:
        assert response.read().decode().split('/')[-1].rsplit('-', 1)[0] == 'us-east5'
    for name, step, revision in TARGETS:
        state = subprocess.check_output(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', name,
            '--project=vision-mix', '--zone=us-east5-b', '--format=value(state)'], text=True).strip()
        assert state == 'READY', (name, state)
        ssh = ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', name,
               '--project=vision-mix', '--zone=us-east5-b', '--worker=0']
        guard = ('test "$(curl -fsS -H Metadata-Flavor:Google '
                 'http://metadata.google.internal/computeMetadata/v1/instance/zone | '
                 'sed "s|.*/||; s/-[^-]*$//")" = us-east5 && mkdir -p ' + REMOTE)
        subprocess.run(ssh + ['--command=' + guard], check=True)
        subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp',
            *[str(ROOT / f) for f in ('run_checkpoint.py', 'prefetch_model.py')],
            f'{name}:{REMOTE}/', '--project=vision-mix', '--zone=us-east5-b', '--worker=0'], check=True)
        digest = hashlib.sha256((ROOT / 'launch-v2.sh').read_bytes()).hexdigest()
        launcher = REMOTE + '/launch-' + digest + '.sh'
        exists = subprocess.run(ssh + ['--command=test -f ' + launcher], check=False)
        if exists.returncode:
            subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp',
                str(ROOT / 'launch-v2.sh'), f'{name}:{launcher}', '--project=vision-mix',
                '--zone=us-east5-b', '--worker=0'], check=True)
        command = (f'nohup bash {shlex.quote(launcher)} {step} {revision} '
                   f'>>{REMOTE}/launcher-step-{step}.log 2>&1 </dev/null & echo LAUNCH_PID=$!')
        subprocess.run(ssh + ['--command=' + command], check=True)
        print(f'LAUNCHED step={step} seed=0 tpu={name}', flush=True)

if __name__ == '__main__':
    main()
