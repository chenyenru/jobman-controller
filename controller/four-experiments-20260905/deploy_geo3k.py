"""Ship only source code, then fetch public HF artifacts on an existing TPU."""
from pathlib import Path
import argparse
import subprocess
import tarfile
import urllib.request

ROOT = Path(__file__).parent
REPO = Path('/home/rebecca/repo/qwen3vl-tpu')
REMOTE = '/home/rebecca/four-experiments-20260905/geo3k'
TPU = 'rebecca-jobman-refresh-extra-east5b-v6e8-x2-20260905-r1-1'

def main():
    global TPU
    parser=argparse.ArgumentParser()
    parser.add_argument('--standby',action='store_true')
    args=parser.parse_args()
    if args.standby:
        TPU='rebecca-jobman-refresh-extra-east5b-v6e8-x2-20260905-r1-2'
    req = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',
                                 headers={'Metadata-Flavor': 'Google'})
    with urllib.request.urlopen(req, timeout=10) as response:
        assert response.read().decode().split('/')[-1].rsplit('-', 1)[0] == 'us-east5'
    state = subprocess.check_output(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', TPU,
        '--project=vision-mix', '--zone=us-east5-b', '--format=value(state)'], text=True).strip()
    assert state == 'READY', state
    archive = ROOT / 'geo3k-source.tar.gz'
    def include(member):
        if any(part in {'.git', '__pycache__', '.pytest_cache', '.venv'} for part in Path(member.name).parts):
            return None
        return member
    with tarfile.open(archive, 'w:gz') as tar:
        for relative in ('qwen3vl', 'scripts', 'config', 'tests', 'vendor/tunix', 'pyproject.toml', 'README.md'):
            tar.add(REPO / relative, arcname='code/' + relative, filter=include)
    ssh = ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', TPU,
           '--project=vision-mix', '--zone=us-east5-b', '--worker=0']
    subprocess.run(ssh + ['--command=mkdir -p ' + REMOTE], check=True)
    subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', str(archive), str(ROOT / 'geo3k_bootstrap.sh'),
        f'{TPU}:{REMOTE}/', '--project=vision-mix', '--zone=us-east5-b', '--worker=0'], check=True)
    mode='GEO3K_PREPARE_ONLY=1' if args.standby else 'GEO3K_PREPARE_ONLY=0'
    subprocess.run(ssh + [f'--command=cd {REMOTE} && tar -xzf geo3k-source.tar.gz && '
        f'nohup env {mode} bash {REMOTE}/geo3k_bootstrap.sh >{REMOTE}/bootstrap.log 2>&1 </dev/null &'], check=True)

if __name__ == '__main__':
    main()
