import sys,shlex,json,re
from pathlib import Path
sys.path.insert(0,'/home/rebecca/grpo-gsm8k-20260912')
import launch_gemma_host_smoke as h
root=h.base.ROOT; d=root/'host-offload-validation'
remote='''import re,json
from pathlib import Path
p=Path('/home/rebecca/grpo-gsm8k-20260912/gemma4-base-grpo-v6e8-host-optimizer-smoke-20260916-r6.worker-0.log')
c={}
for line in p.read_text().splitlines():
 m=re.search(r'Config param ([^:]+): (.*)',line)
 if m:c[m[1]]=m[2]
print(json.dumps(c))
'''
x=json.loads(h.base.ssh('python3 -c '+shlex.quote(remote),True).stdout)
(d/'runtime-resolved-config.r6.json').write_text(json.dumps(x,indent=2)+'\n')
old=json.loads((d/'runtime-resolved-config.json').read_text())
print('CONFIG_FIELDS',len(x),'OLD_FIELDS',len(old))
print('DIFFERENCES',json.dumps({k:[old.get(k),x.get(k)] for k in set(old)|set(x) if old.get(k)!=x.get(k)},indent=2))
