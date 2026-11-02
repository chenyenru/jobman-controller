"""Bounded exact-claim SFT setup inspection; never launches or retries."""
import argparse,json,shlex,time
from sft_transport import for_claim
from prepare_attempt import ROOT
from checkpoint_lifecycle import atomic
REMOTE=r'''
import json,pathlib,subprocess,sys
q=json.load(sys.stdin);root=pathlib.Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma');work=pathlib.Path('/home/rebecca/gemma4-cot6144-runtime')
a=json.loads((root/'saved-attempt.json').read_text())
if a['run_id']!=q['run_id'] or str(a['cloud_node_id'])!=q['node_id']:raise ValueError('Setup physical attempt differs')
result={}
for name,file in [('status','bootstrap-status.json'),('owner','bootstrap-owner.json')]:
 p=work/file
 if p.exists():
  if p.is_symlink() or p.stat().st_size>65536:raise ValueError('Invalid setup record')
  result[name]=json.loads(p.read_text())
p=work/'bootstrap.log'
if p.exists():
 if p.is_symlink():raise ValueError('Symlinked setup log')
 with p.open('rb') as f:f.seek(max(0,p.stat().st_size-32768));result['log_tail']=f.read(32768).decode(errors='replace')
unit='gemma-cot6144-setup-'+q['run_id']
r=subprocess.run(['systemctl','show',unit,'-p','ActiveState','-p','SubState','-p','Result','-p','ExecMainStatus'],capture_output=True,text=True,timeout=15)
if r.returncode:raise ValueError('Setup unit inspection failed')
result['unit']=dict(line.split('=',1) for line in r.stdout.splitlines() if '=' in line)
print(json.dumps(result))
'''
def classify(e,run):
 for name in ('status','owner'):
  if e.get(name,{}).get('run_id')!=run:raise ValueError('Missing or mismatched setup '+name)
 s=e['status'];u=e['unit']
 if s.get('error') or u.get('ActiveState')=='failed':return 'SETUP_FAILED'
 if s.get('phase')=='RUNTIME_INSTALLED_NOT_TPU_VALIDATED' and s.get('exit_code')==0 and u.get('ActiveState')=='inactive' and u.get('Result')=='success':return 'SETUP_COMPLETE_NOT_TPU_VALIDATED'
 if u.get('ActiveState') in ('active','activating'):return 'SETUP_PROCESS_ACTIVE_PROGRESS_UNVERIFIED'
 return 'SETUP_INCOMPLETE_REQUIRES_INSPECTION'
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);a=p.parse_args();t=for_claim(a.run_id)
 e=json.loads(t.ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps({'run_id':a.run_id,'node_id':t.binding['node_id']}),timeout=60))
 result=dict(run_id=a.run_id,node_id=t.binding['node_id'],observed_at=time.time(),state=classify(e,a.run_id),evidence=e)
 atomic(ROOT/'controller-attempts'/f'{a.run_id}-setup-inspection.json',result)
 print(json.dumps({k:v for k,v in result.items() if k!='evidence'}))
if __name__=='__main__':main()
