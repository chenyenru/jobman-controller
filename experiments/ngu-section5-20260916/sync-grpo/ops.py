import json,pathlib,subprocess,shlex,os,time
R=pathlib.Path(__file__).parent
TPU='rebecca-jobman-europe-west4-v6e8-extra--r5a2892cef90150d36f3e'
RID='europe-west4-v6e8-extra-20260914:0'
EXP='qwen3-4b-base-deepscaler-sync-grpo-20260917'
T='/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5'
known=pathlib.Path('/home/rebecca/.ssh/google_compute_known_hosts').read_text().splitlines()
aliases=[s.split()[0] for s in known if s.startswith('tpu.5403051650814008472-0-')]
assert len(aliases)==1
HOST=['ssh','-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=/home/rebecca/.ssh/google_compute_known_hosts','-o','HostKeyAlias='+aliases[0],'-o','ConnectTimeout=20','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','rebecca@34.6.193.221']
def ssh(s,input=None,timeout=180):
 p=subprocess.run(HOST+[s],input=input,text=True,capture_output=True,timeout=timeout)
 if p.returncode:raise RuntimeError(p.stderr[-3000:])
 return p.stdout
def rpc(s):return json.loads(ssh('python3 -c '+shlex.quote(s)).strip().splitlines()[-1])
def save(p,x):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');os.replace(t,p)
if __name__=='__main__':
 print(ssh("ls /home/rebecca/eval-autostart-20260916/attempts/qwen-sft-gsm8k-5403051650814008472; cat /home/rebecca/eval-autostart-20260916/attempts/qwen-sft-gsm8k-5403051650814008472/status.json; test -x "+T+"/venv/bin/python && "+T+"/venv/bin/python -c 'import importlib.metadata as m; print({n:m.version(n) for n in [\"maxtext\",\"vllm\",\"tpu-inference\",\"transformers\",\"jax\"]})'"))
