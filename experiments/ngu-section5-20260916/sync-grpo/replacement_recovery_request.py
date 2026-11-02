"""Fenced bootstrap receipt handoff; no installation or training dispatch."""
import json,shlex
from replacement_manifest import validate

REMOTE=r'''
import json,os,pathlib,sys
q=json.load(sys.stdin)
root=pathlib.Path(q['root'])
if any(p.is_symlink() for p in [root,*root.parents]):raise ValueError('Symlinked recovery root')
claim=json.loads((root/'claim.json').read_text())
if any(claim.get(k)!=q['request'].get(k) for k in ('run_id','boot_id')):raise ValueError('Worker claim/boot differs')
boot=pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()
if boot!=claim['boot_id']:raise ValueError('Worker rebooted')
step=q['request']['checkpoint']['optimizer_step']
if step!=19:raise ValueError('Current recovery smoke only permits step19')
for name in ('latest-committed.json','latest-durable.json'):
 p=root/name
 if p.exists():
  v=json.loads(p.read_text())
  if type(v.get('optimizer_step')) is not int or v['optimizer_step']>step:raise ValueError('Newer progress must not be discarded')
p=root/'replacement-recovery.json'
if p.exists():
 if p.is_symlink() or json.loads(p.read_text())!=q['request']:raise ValueError('Existing recovery request differs')
else:
 fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
 with os.fdopen(fd,'w') as f:json.dump(q['request'],f);f.flush();os.fsync(f.fileno())
print(json.dumps({'run_id':claim['run_id'],'boot_id':boot,'optimizer_step':step,'state':'RECOVERY_REQUEST_STAGED_NOT_DISPATCHED'}))
'''

def stage(transport,attempt,manifest,protocol_hash):
    b=transport.binding
    for key,expected in [('run_id',b['run_id']),('identity',b['identity']),('node_id',b['node_id'])]:
        if attempt.get(key)!=expected:raise ValueError('Recovery staging identity differs')
    if attempt.get('phase')!='SOURCE_ARCHIVE_STAGED_NOT_INSTALLED' or not attempt.get('boot_id'):
        raise ValueError('Completed source staging and worker boot required')
    receipt=attempt['checkpoint'];validate(manifest,receipt,protocol_hash)
    if receipt.get('optimizer_step')!=19:raise ValueError('Current authorized recovery smoke only permits step19')
    request={'run_id':b['run_id'],'boot_id':attempt['boot_id'],'checkpoint':receipt}
    root='/home/rebecca/ngu-section5-20260916/sync-grpo'
    response=json.loads(transport.ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps({'root':root,'request':request}),timeout=90))
    if (response.get('run_id')!=request['run_id'] or response.get('boot_id')!=request['boot_id']
            or response.get('optimizer_step')!=19 or response.get('state')!='RECOVERY_REQUEST_STAGED_NOT_DISPATCHED'):
        raise ValueError('Recovery request receipt differs')
    return response
