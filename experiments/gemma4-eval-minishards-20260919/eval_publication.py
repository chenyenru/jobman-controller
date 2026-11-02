"""Dispatch and poll a params-only checkpoint publication on the source region's CPU publisher.

Used by the eval queue when pending work is locked to a checkpoint's region while idle capacity
exists elsewhere (2026-09-23: human-reference SFT checkpoint in rebecca_east5, idle v6e-32s in
us-central1). Publisher VMs, venvs and the credential approval come from the central config.
"""
import json, shlex, subprocess, sys, time
from pathlib import Path

CENTRAL = Path('/home/rebecca/controller/central-recovery-20260920')
HERE = Path(__file__).parent
REMOTE_ROOT = '/home/rebecca/eval-checkpoint-publications'

REMOTE = '''import sys,json,pathlib,subprocess,os
q=json.load(sys.stdin);r=pathlib.Path(q['root']);r.mkdir(parents=True,exist_ok=True)
receipt=r/'receipt.json'
if receipt.exists():print(json.dumps(dict(phase='COMPLETE',receipt=json.loads(receipt.read_text()))));sys.exit(0)
u=q['unit'];state=subprocess.run(['systemctl','--user','show',u,'--property=ActiveState','--value'],capture_output=True,text=True).stdout.strip()
if state in ['active','activating']:print(json.dumps({'phase':'PUBLISHING'}));sys.exit(0)
(r/'publish_eval_checkpoint.py').write_text(q['script']);(r/'publication.json').write_text(json.dumps(q['config']))
f=r/'.hf-token';fd=os.open(f,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
with os.fdopen(fd,'w') as out:out.write(q['token'])
subprocess.run(['systemctl','--user','reset-failed',u],capture_output=True)
p=subprocess.run(['systemd-run','--user','--collect','--unit='+u,'--property=UMask=0077','--property=WorkingDirectory='+str(r),'--property=StandardOutput=append:'+str(r/'publish.log'),'--property=StandardError=append:'+str(r/'publish.log'),q['python'],'-u',str(r/'publish_eval_checkpoint.py')],capture_output=True,text=True)
if p.returncode:raise SystemExit(p.stderr[-800:])
print(json.dumps({'phase':'PUBLISHING','started':True}))
'''

POLL = '''import sys,json,pathlib
r=pathlib.Path(sys.argv[1]);out={}
for n in ['status.json','receipt.json']:
 p=r/n
 if p.exists():out[n]=json.loads(p.read_text())
log=r/'publish.log';out['log_tail']=log.read_text()[-600:] if log.exists() else ''
print(json.dumps(out))
'''


def relay(region):
  config = json.loads((CENTRAL / 'config.json').read_text())
  assert config.get('regional_publication_approval', {}).get('enabled'), 'regional publication not approved'
  sys.path.insert(0, str(CENTRAL))
  from regional_bridge_dispatch import APPROVED
  r = config['checkpoint_relays'][region]
  assert (r['instance'], r['zone']) == APPROVED[region], 'publisher not in the approved list'
  return r


def _ssh(r, command, input=None, timeout=300):
  p = subprocess.run(['gcloud', 'compute', 'ssh', 'rebecca@' + r['instance'], '--project=vision-mix', '--zone=' + r['zone'], '--quiet',
                      '--command=' + command], input=input, capture_output=True, text=True, timeout=timeout)
  if p.returncode:
    raise RuntimeError(p.stderr[-1200:])
  return p.stdout


def dispatch(spec):
  """spec: repo, step, bucket, region, prefix, readme, key (publication id), manifest_extra?"""
  from huggingface_hub import get_token
  r = relay(spec['region']); token = get_token(); assert token
  payload = dict(root=f"{REMOTE_ROOT}/{spec['key']}", unit='eval-checkpoint-publish-' + spec['key'], python=r['python'],
                 script=(HERE / 'publish_eval_checkpoint.py').read_text(), token=token,
                 config={k: spec[k] for k in ('repo', 'step', 'bucket', 'region', 'prefix', 'readme', 'manifest_extra') if k in spec})
  return json.loads(_ssh(r, 'python3 -c ' + shlex.quote(REMOTE), input=json.dumps(payload)).strip().splitlines()[-1])


def poll(spec):
  r = relay(spec['region'])
  return json.loads(_ssh(r, 'python3 -c ' + shlex.quote(POLL) + ' ' + shlex.quote(f"{REMOTE_ROOT}/{spec['key']}"), timeout=120).strip().splitlines()[-1])


HUMAN233 = dict(
    key='human233',
    repo='dureduck/gemma4-26b-a4b-gsm8k-sft-step233-human-reference-maxtext',
    step=233, bucket='rebecca_east5', region='us-east5',
    prefix='afterpretraining/gemma4-26b-a4b-gsm8k-sft-step233-hfbridge-186f7e33/0/items/',
    manifest_extra=dict(source_model='dureduck/gemma-4-26b-a4b-gsm8k-sft-step233', source_model_revision='186f7e3348822f36e1d13357c1f9432da752bf47',
                        base_model='google/gemma-4-26B-A4B', base_model_revision='24548b62aa021d562695c04aaf7758a1ea47990b',
                        training='SFT on openai/gsm8k reference solutions, 233 steps, global batch 32, lr 1e-5, max length 1024, seed 42'),
    readme=('---\nlibrary_name: maxtext\nbase_model: google/gemma-4-26B-A4B\ndatasets:\n- openai/gsm8k\n---\n'
            '# Gemma 4 26B-A4B GSM8K SFT (human reference solutions), step 233, MaxText params\n\n'
            'Params-only MaxText/Orbax checkpoint converted from `dureduck/gemma-4-26b-a4b-gsm8k-sft-step233` '
            '(revision 186f7e33). Published so evaluations can run in any region without copying buckets across regions. '
            'Layout: `checkpoints/233/model_params/`, tag `checkpoint-233`, `publication-manifest.json` records source object '
            'generations and payload hashes. No optimizer state, no credentials, no source data.\n'),
)

if __name__ == '__main__':
  print(json.dumps(dispatch(HUMAN233) if sys.argv[1:] == ['dispatch'] else poll(HUMAN233), indent=1))
