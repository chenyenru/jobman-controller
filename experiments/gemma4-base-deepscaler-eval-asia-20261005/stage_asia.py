"""Stage nonsecret evaluator inputs on one asia-northeast1 TPU host (cloned from the step-153 eval's east_stage.py).

Code, tokenizer and data travel from the controller over SSH; packages come from PyPI/GitHub on the host (bootstrap_asia.py).
No Cloud Storage copy is made here, so nothing crosses regions inside Google Cloud.
"""
import json,pathlib,shlex,subprocess,tarfile,tempfile
P=pathlib.Path(__file__).parent
HOME=pathlib.Path('/home/rebecca')
G=HOME/'gsm8k-distilled-6144-20260916/gemma'
DATA=HOME/'gemma4-cot6144-eval-20260919'
RT=HOME/'gemma4-cot6144-eval-runtime'
S=HOME/'gemma4-sft80-rlvr-step153-eval-20261004'

def stage(n,remote,ssh):
 assert n['name'].split('/')[3].rsplit('-',1)[0] in ('asia-northeast1','europe-west4')
 if remote(n,'test -f '+str(P/'runtime-staged.json')+' && echo yes || echo no').strip()=='yes':return
 # 2026-10-08: fetch MaxText, uv and the tokenizer on the host from their public sources (verified against the controller's
 # copies by fetch_public.py) instead of streaming them from us-east5, which billed as inter-region egress. Any item that
 # cannot be fetched and verified is streamed from the controller as before.
 fetched={}
 try:
  code="import pathlib,json,sys;q=json.load(sys.stdin);p=pathlib.Path("+repr(str(P))+");p.mkdir(parents=True,exist_ok=True);(p/'fetch_public.py').write_text(q['code'])"
  remote(n,'python3 -c '+shlex.quote(code),dict(code=(P/'fetch_public.py').read_text()))
  fetched=json.loads(remote(n,'python3 '+shlex.quote(str(P/'fetch_public.py')),json.loads((P/'public-sources.json').read_text()),timeout=1200).strip().splitlines()[-1])
 except Exception as exc:fetched={'error':str(exc)[:500]}
 ok=lambda k:isinstance(fetched.get(k),dict) and fetched[k].get('ok') is True
 (P/'stage-receipts').mkdir(exist_ok=True);(P/'stage-receipts'/(n['name'].split('/')[-1]+'.json')).write_text(json.dumps(fetched))
 with tempfile.TemporaryFile() as archive:
  with tarfile.open(fileobj=archive,mode='w') as tar:
   def add(src,dest):
    tar.add(str(src),arcname=str(dest.relative_to(HOME)),filter=lambda x:None if any(y in x.name.split('/') for y in ['.git','__pycache__']) else x)
   if not ok('maxtext'):add(HOME/'gsm8k-distilled-6144-20260916/sft-runtime-sources/maxtext',RT/'maxtext')
   for name in ['attentions.py','attention_op.py']:add(DATA/'cache-fix'/name,RT/'maxtext/src/maxtext/layers'/name)
   add(G/'europe-v6e16-production/tracked_entry.py',DATA/'tracked_entry.py')
   for name in ['data','tokenizer','chat_template.jinja','bootstrap_asia.py','convert.sh']:
    if name=='tokenizer' and ok('tokenizer'):continue
    add(P/name,P/name)
   add(G/'install_interpreter.py',P/'install_interpreter.py')
   add(G/'europe-v6e16-production/runtime-setup/bootstrap_runtime.py',P/'replay_bootstrap.py')
   add(G/'runtime-installed-provenance.json',P/'runtime-installed-provenance.json')
   add(G/'runtime-source-review/prepared/sharding_utils.py',P/'sharding_utils.py')
   add(S/'reference/gsm8k/protocol.json',P/'reference-protocol.json')
   if not ok('uv'):add(HOME/'gsm8k-distilled-6144-20260916/runtime-build-tools/bin/uv',P/'uv')
   add(HOME/'ngu-section5-20260916/sync-grpo/replacement-staging/python-3.12.14.tar.gz',P/'python-3.12.14.tar.gz')
  archive.seek(0)
  subprocess.run(ssh(n)+['tar -C /home/rebecca -xf -'],stdin=archive,check=True,capture_output=True,timeout=600)
 try:remote(n,'python3 '+shlex.quote(str(P/'bootstrap_asia.py'))+' > '+shlex.quote(str(P/'asia-bootstrap.log'))+' 2>&1',timeout=2400)
 except Exception as exc:
  tail=remote(n,'tail -n 15 '+shlex.quote(str(P/'asia-bootstrap.log')),timeout=30)
  raise RuntimeError('Asia runtime setup failed: '+tail[-2200:]) from exc
