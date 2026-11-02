import json,sys,shlex,hashlib,base64
from pathlib import Path
ROOT=Path(__file__).parent;S=ROOT.parent;sys.path.insert(0,str(S))
import stage_bootstrap
from transport import for_claim
c=json.loads((ROOT/'claim.json').read_text());t=for_claim(c['run_id'])
old=Path('/home/rebecca/gemma4-step1-hf-transfer-20260918')
text=(old/'download_east.py').read_text().replace(str(old),str(ROOT/'hf-import')).replace('rebecca_east5','rebecca_europe_west4').replace('us-east5','europe-west4').replace('US-EAST5','EUROPE-WEST4').replace('EAST5','EUROPE')
files={'download.py':text.encode(),'hf-complete.json':(old/'hf-complete.json').read_bytes()}
r=ROOT/'hf-import';t.ssh('mkdir -p '+shlex.quote(str(r)),timeout=30)
remote=stage_bootstrap.REMOTE.replace(str(S),str(r));a=remote.index('allowed=');b=remote.index('\nif q',a);remote=remote[:a]+'allowed='+repr(set(files))+remote[b:]
for n,raw in files.items():t.ssh('python3 -c '+shlex.quote(remote),input=json.dumps(dict(name=n,payload=base64.b64encode(raw).decode(),sha256=hashlib.sha256(raw).hexdigest())),timeout=60)
command='set -Eeuo pipefail\ncd '+shlex.quote(str(r))+'\n'+str(ROOT/'runtime-setup/worker-staging/uv')+' venv --python '+str(ROOT/'runtime-setup/worker-staging/python-3.12.14/bin/python3')+' venv\n'+str(ROOT/'runtime-setup/worker-staging/uv')+' pip install --python venv/bin/python requests google-crc32c google-cloud-storage huggingface-hub\nexec venv/bin/python -u download.py --receipt hf-complete.json > import.log 2>&1'
# Discover the interpreter from the verified setup receipt, not a guessed archive layout.
p=json.loads((ROOT/'runtime-dispatch-worker-0.json').read_text())['python']
command=command.replace(str(ROOT/'runtime-setup/worker-staging/python-3.12.14/bin/python3'),p)
unit='gemma-cot6144-europe-hf-import-'+c['run_id']
print(t.ssh('sudo -n systemd-run --unit='+unit+' --uid=rebecca --property=RuntimeMaxSec=7200 /bin/bash -lc '+shlex.quote(command),timeout=60))
(ROOT/'import-dispatch.json').write_text(json.dumps(dict(unit=unit,run_id=c['run_id']),indent=2)+'\n')
