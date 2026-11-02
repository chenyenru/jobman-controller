from control import *
import hashlib,netrc,tarfile,os
p=json.loads((ROOT/'protocol.json').read_text())
p['file_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['config.yaml','entry.py','worker.py','verl_reward.py','prepare_verl_data.py','run_verl.sh','source/qwen3vl/grpo/parity_eval.py','source/qwen3vl/grpo/runner.py','source/qwen3vl/grpo/data.py','source/qwen3vl/grpo/training.py','source/qwen3vl/reward_fn/geo3k.py']}
p['known_cross_framework_differences']=['JAX versus PyTorch/vLLM numerical kernels and PRNG; compare learning statistically, not identical sampled text','Evaluation decoding/scoring/prompt protocol matched; full GPU execution and prompt-token parity audit pending GPU runtime']
(ROOT/'protocol.json').write_text(json.dumps(p,indent=2,sort_keys=True)+'\n')
files=['entry.py','worker.py','launch_worker.sh','protocol.json','config.yaml','verl_reward.py','test_parity.py','source/qwen3vl/grpo/parity_eval.py','source/qwen3vl/grpo/runner.py']
with tarfile.open(ROOT/'launch.tar.gz','w:gz') as tar:
 for f in files:tar.add(ROOT/f,arcname=f)
def one(i):
 subprocess.run(['scp','-q','-o','BatchMode=yes','-i',KEY,str(ROOT/'launch.tar.gz'),'rebecca@'+hosts()[i]+':'+str(ROOT)+'/launch.tar.gz'],check=True,timeout=60)
 r=ssh(i,f'cd {ROOT} && tar -xzf launch.tar.gz --no-same-owner --no-same-permissions');r.check_returncode()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(one,range(8)))
auth=netrc.netrc().authenticators('api.wandb.ai');assert auth and auth[2]
# Send only the W&B credential to the explicitly approved training worker 0.
r=subprocess.run(['ssh','-o','BatchMode=yes','-i',KEY,'rebecca@'+hosts()[0],f'umask 077; mkdir -p {ROOT}/.auth; cat >{ROOT}/.auth/wandb'],input=auth[2],text=True,capture_output=True,timeout=30);r.check_returncode()
r=ssh(0,f'cd {ROOT} && JAX_PLATFORMS=cpu PYTHONPATH={ROOT}/source {ROOT}/venv/bin/python -m pytest test_parity.py -q',timeout=120)
print(r.stdout);print(r.stderr[-2000:]);r.check_returncode()
