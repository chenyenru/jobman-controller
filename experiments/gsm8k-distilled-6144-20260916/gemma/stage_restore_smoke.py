"""Stage step-one SFT restore inputs under the existing initial-smoke claim."""
import argparse,inspect,json,shlex,time
from pathlib import Path
from prepare_attempt import ROOT,validate_restore_capture
from dispatch_smoke import request
from checkpoint_lifecycle import atomic
from sft_transport import for_claim

def build(initial,attempt,capture,index,binding):
    request(attempt,binding)
    if initial.get('restore_step')!=0 or attempt.get('restore_step')!=1:raise ValueError('Expected initial-to-step-one handoff')
    validate_restore_capture(attempt,initial,capture)
    receipt=capture['receipt']
    for key in ('run_id','worker','tpu_name','optimizer_step','recipe_hash','data_hash','manifest_uri','manifest_sha256'):
        if key not in receipt or index.get(key)!=receipt[key]:raise ValueError('Indexed durable receipt differs from capture')
    if index.get('identity')!=attempt['identity']:raise ValueError('Indexed physical identity differs')
    return dict(initial=initial,attempt=attempt,receipt=receipt,capture=capture)

REMOTE=r'''
import fcntl,json,pathlib,sys
q=json.load(sys.stdin);root=pathlib.Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma');sys.path.insert(0,str(root))
from checkpoint_lifecycle import atomic
from prepare_attempt import validate_restore_capture
with (root/'worker-launch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 current=json.loads((root/'saved-attempt.json').read_text())
 if current not in (q['initial'],q['attempt']):raise ValueError('Existing worker attempt differs')
 capture={'status':json.loads((root/'worker-0.status.json').read_text()),'receipt':json.loads((root/'checkpoint-index.json').read_text())}
 validate_restore_capture(q['attempt'],q['initial'],capture)
 if capture['receipt']!=q['receipt']:raise ValueError('Worker checkpoint advanced or changed')
 for prefix in ('dispatched-','controller-dispatched-'):
  if (root/(prefix+q['attempt']['run_id']+'-restore1.json')).exists():raise ValueError('Inspect prior restore dispatch')
 receipt=root/'restore-receipt.json'
 if receipt.exists():
  if receipt.is_symlink() or json.loads(receipt.read_text())!=q['receipt']:raise ValueError('Existing restore receipt differs')
 else:atomic(receipt,q['receipt'])
 atomic(root/'saved-attempt.json',q['attempt'])
print(json.dumps({'run_id':q['attempt']['run_id'],'state':'RESTORE_INPUTS_STAGED_NOT_VALIDATED'}))
'''
REMOTE=REMOTE.replace('from prepare_attempt import validate_restore_capture',inspect.getsource(validate_restore_capture))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);a=p.parse_args();t=for_claim(a.run_id)
    d=ROOT/'controller-attempts';initial=json.loads((d/f'{a.run_id}-restore0.json').read_text());attempt=json.loads((d/f'{a.run_id}-restore1.json').read_text())
    q=build(initial,attempt,json.loads((ROOT/'controller-receipt-capture.json').read_text()),json.loads((ROOT/'controller-checkpoint-index.json').read_text()),t.binding)
    result=json.loads(t.ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(q),timeout=90))
    if result.get('run_id')!=a.run_id:raise ValueError('Restore staging response differs')
    atomic(d/f'{a.run_id}-restore-inputs.json',dict(result,at=time.time()));print(json.dumps(result))
if __name__=='__main__':main()
