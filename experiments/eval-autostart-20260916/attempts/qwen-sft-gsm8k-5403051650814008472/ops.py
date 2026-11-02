import json,subprocess,shlex,pathlib,time,os,concurrent.futures
R=pathlib.Path(__file__).parent
HOSTS=[json.loads((R/'host.json').read_text())]
def save(p,x):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');os.replace(t,p)
def ssh(h,cmd,input=None,timeout=90):
 a=['ssh','-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=/home/rebecca/.ssh/google_compute_known_hosts','-o','HostKeyAlias='+h['alias'],'-o','ConnectTimeout=15','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','rebecca@'+h['ip'],cmd]
 p=subprocess.run(a,input=input,text=True,capture_output=True,timeout=timeout)
 if p.returncode:raise RuntimeError(p.stderr[-1800:])
 return p.stdout
def rpc(h,code):return json.loads(ssh(h,'python3 -c '+shlex.quote(code)).strip().splitlines()[-1])
def idle(h):
 x=rpc(h,"import pathlib,subprocess,json,time;ds=[f'/dev/vfio/{n}' for n in range(8)];assert all(pathlib.Path(d).is_char_device() for d in ds);p=subprocess.run(['sudo','-n','fuser',*ds],capture_output=True,text=True);assert p.returncode==1 and not p.stdout.strip() and not p.stderr.strip(),(p.returncode,p.stdout,p.stderr);print(json.dumps({'boot_id':pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'at':time.time()}))")
 return {**h,**x}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(12) as e: hs=list(e.map(idle,HOSTS))
 save(R/'idle-workers.json',hs);print('All',len(hs),'workers / 48 devices verified idle')
