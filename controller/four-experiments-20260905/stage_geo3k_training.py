"""Stage tested production sources separately from the live smoke process."""
from pathlib import Path
import subprocess

ROOT = '/home/rebecca/four-experiments-20260905/geo3k'
REPO = Path('/home/rebecca/repo/qwen3vl-tpu')
TPU = 'rebecca-jobman-refresh-extra-east5b-v6e8-x2-20260905-r1-1'
FLAGS = ['--project=vision-mix', '--zone=us-east5-b', '--worker=0']

def main():
    ssh = ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', TPU, *FLAGS]
    subprocess.run(ssh + [f'--command=test -d {ROOT}/code-production || cp -a {ROOT}/code {ROOT}/code-production'], check=True)
    for name in ['qwen3vl/grpo/data.py', 'qwen3vl/grpo/runner.py',
                 'tests/geo3k_data_test.py', 'tests/geo3k_config_test.py',
                 'config/grpo/geo3k-2b-train.yaml']:
        subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', str(REPO / name),
                        f'{TPU}:{ROOT}/code-production/{name}', *FLAGS], check=True)
    command = (f'cd {ROOT}/code-production && PYTHONPATH={ROOT}/code-production JAX_PLATFORMS=cpu '
               f'{ROOT}/venv/bin/python -m pytest tests/geo3k_reward_test.py '
               'tests/geo3k_config_test.py tests/geo3k_data_test.py tests/grpo_config_test.py -q')
    subprocess.run(ssh + ['--command=' + command], check=True)

if __name__ == '__main__':
    main()
