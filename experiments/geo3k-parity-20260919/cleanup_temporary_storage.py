"""Remove only this experiment's temporary mounts and exact exports."""
from control import *
import time

def cleanup():
    auth=json.loads((ROOT/'storage-authorized.json').read_text())
    shared=str(ROOT/'shared');assert auth['directory']==shared and not auth['persistent_export']
    def command(i):
        if i==0:return 'true'
        code=f'''
from pathlib import Path
import json,subprocess
R=Path({str(ROOT)!r});s=json.loads((R/'status'/{'worker-'+str(i)+'.json'!r}).read_text())
assert s['state']=='SUCCEEDED' and not Path('/proc/'+str(s['child_pid'])).exists()
path=R/'shared'
if subprocess.run(['mountpoint','-q',str(path)]).returncode==0:
 source=subprocess.check_output(['findmnt','-T',str(path),'-n','-o','SOURCE'],text=True).strip()
 assert source.endswith(':'+str(path))
 subprocess.run(['sudo','-n','umount',str(path)],check=True,timeout=20)
'''
        return 'python3 -c '+shlex.quote(code)
    for r in parallel(command,45):r.check_returncode()
    code=f'''
import subprocess
for ip in {auth['clients']!r}:
 subprocess.run(['sudo','-n','exportfs','-u',ip+':'+{shared!r}],check=True)
'''
    r=ssh(0,'python3 -c '+shlex.quote(code));r.check_returncode()
    (ROOT/'temporary-storage-cleaned.json').write_text(json.dumps(dict(at=time.time(),directory=shared)))
if __name__=='__main__':cleanup()
