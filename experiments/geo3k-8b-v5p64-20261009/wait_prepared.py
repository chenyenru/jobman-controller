from control import *
import time,sys
deadline=time.time()+3600
while time.time()<deadline:
 rs=parallel(f'if test -s {ROOT}/prepared.json; then echo READY; elif pgrep -u rebecca -f "{ROOT}/prepare.sh" >/dev/null; then echo RUNNING; else echo STOPPED; fi; tail -n 2 {ROOT}/prepare.log | tr -cd "[:print:] " | tail -c 300',timeout=45)
 states=[(r.stdout.split()[:1] or ['SSHFAIL'])[0] for r in rs]
 print(time.strftime('%H:%M:%S'),states,flush=True)
 if all(s=='READY' for s in states):print('ALL_PREPARED');sys.exit(0)
 if any(s=='STOPPED' for s in states):
  for i,r in enumerate(rs):
   if r.stdout.startswith('STOPPED'):print('worker',i,'STOPPED tail:',r.stdout[:600])
  sys.exit(1)
 time.sleep(60)
print('TIMEOUT');sys.exit(2)
