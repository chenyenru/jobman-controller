"""Stage local, nonsecret evaluator inputs only within us-east5."""
import json,pathlib,shlex,subprocess,tarfile,tempfile,urllib.request
P=pathlib.Path(__file__).parent
HOME=pathlib.Path('/home/rebecca')
G=HOME/'gsm8k-distilled-6144-20260916/gemma'
DATA=HOME/'gemma4-cot6144-eval-20260919'
RT=HOME/'gemma4-cot6144-eval-runtime'

def stage(n,remote,ssh):
 assert n['name'].split('/')[3].rsplit('-',1)[0] in ['us-east5','us-central1','europe-west4']
 zone=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'}),timeout=10).read().decode().split('/')[-1]
 assert zone.rsplit('-',1)[0]=='us-east5'
 # The pinned runtime is shared with the step-153 eval (same paths, same pins); the worker re-verifies the MaxText file hashes.
 # The same pinned runtime staged by the step-153 eval or the behavior-sampling run counts (same paths, same pins).
 if remote(n,'test -f '+str(P/'runtime-staged.json')+' -o -f /home/rebecca/gemma4-sft80-rlvr-step153-eval-20261004/runtime-staged.json -o -f /home/rebecca/gemma4-behavior-sampling-east5-20261009/runtime-staged.json && echo yes || echo no').strip()=='yes':return
 with tempfile.TemporaryFile() as archive:
  with tarfile.open(fileobj=archive,mode='w') as tar:
   def add(src,dest):
    tar.add(str(src),arcname=str(dest.relative_to(HOME)),filter=lambda x:None if any(y in x.name.split('/') for y in ['.git','__pycache__']) else x)
   add(HOME/'gsm8k-distilled-6144-20260916/sft-runtime-sources/maxtext',RT/'maxtext')
   for name in ['attentions.py','attention_op.py']:add(DATA/'cache-fix'/name,RT/'maxtext/src/maxtext/layers'/name)
   for name in ['gsm8k.json','math500.json','gsm8k-source.json','math500-source.json']:add(DATA/name,DATA/name)
   add(G/'data/tokenizer',DATA/'tokenizer');add(G/'europe-v6e16-production/chat_template.jinja',DATA/'chat_template.jinja');add(G/'europe-v6e16-production/tracked_entry.py',DATA/'tracked_entry.py')
   for name in ['scoring_worker.py','scoring-versions.json']:add(HOME/'gemma4-math-transfer-20260915'/name,DATA/name)
   for name in ['bootstrap_east.py']:add(P/name,P/name)
   add(G/'install_interpreter.py',P/'install_interpreter.py')
   add(G/'europe-v6e16-production/runtime-setup/bootstrap_runtime.py',P/'replay_bootstrap.py')
   add(G/'runtime-installed-provenance.json',P/'runtime-installed-provenance.json')
   add(G/'runtime-source-review/prepared/sharding_utils.py',P/'sharding_utils.py')
   add(P/'reference/gsm8k/protocol.json',P/'reference-protocol.json')
   add(HOME/'gsm8k-distilled-6144-20260916/runtime-build-tools/bin/uv',P/'uv')
   add(HOME/'ngu-section5-20260916/sync-grpo/replacement-staging/python-3.12.14.tar.gz',P/'python-3.12.14.tar.gz')
  archive.seek(0)
  subprocess.run(ssh(n)+['tar -C /home/rebecca -xf -'],stdin=archive,check=True,capture_output=True,timeout=300)
 try:remote(n,'python3 '+shlex.quote(str(P/'bootstrap_east.py'))+' > '+shlex.quote(str(P/'east-bootstrap.log'))+' 2>&1',timeout=2400)
 except Exception as exc:
  tail=remote(n,'tail -n 15 '+shlex.quote(str(P/'east-bootstrap.log')),timeout=30)
  raise RuntimeError('East runtime setup failed: '+tail[-2200:]) from exc
