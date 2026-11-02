"""Run bench_cb_check.py on all 8 hosts after the cb-bench unit; stage dev-opt4/source with a tree sha256; fetch logs.
usage: run.py [ENV=VALUE ...] (e.g. CB_SLOTS=128 CB_MIN=32)"""
import hashlib,json,shlex,subprocess,sys,time
sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
ENV=' '.join(shlex.quote(a) for a in sys.argv[1:]);D=ROOT/'analysis/cb-check'
def note(**kw):print(json.dumps(dict(at=time.strftime('%H:%M:%S',time.gmtime()),**kw)),flush=True)
assert (ROOT/'PAUSE').exists(),'v3 must stay paused'
while subprocess.run(['systemctl','--user','is-active','--quiet','geo3k-v3-cb-bench-20261012.service']).returncode==0:time.sleep(20)
cloud();idle();note(event='tpu-idle')
SRC=ROOT/'dev-opt4/source';TGZ=D/'dev-opt4-source.tgz'
subprocess.run(['tar','--exclude=__pycache__','--exclude=*.egg-info','--exclude=.git','--exclude=.ruff_cache','-czf',str(TGZ),'-C',str(ROOT/'dev-opt4'),'source'],check=True)
MAN="find . -type f -not -path '*/__pycache__/*' -not -path '*.egg-info*' -not -path './.git/*' -not -path './.ruff_cache/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum"
want=subprocess.run(f'cd {SRC} && {MAN}',shell=True,capture_output=True,text=True,check=True).stdout.split()[0]
files=['bench_cb_check.py','launch.sh'];fh={f:hashlib.sha256((D/f).read_bytes()).hexdigest() for f in files}
for i in range(8):
    ssh(i,f'mkdir -p {D}',30)
    for f in files:scp_to(i,D/f,D/f).check_returncode()
    scp_to(i,TGZ,TGZ,600).check_returncode()
got=[r.stdout.split()[0] if r.stdout.strip() else r.stderr for r in parallel(f'rm -rf {SRC} && mkdir -p {ROOT}/dev-opt4 && tar xzf {TGZ} -C {ROOT}/dev-opt4 && cd {SRC} && {MAN}',180)]
assert all(g==want for g in got),(want,got)
for r in parallel(f'cd {D} && sha256sum '+' '.join(files),60):
    h={l.split()[1]:l.split()[0] for l in r.stdout.strip().split('\n')};assert h==fh,(h,fh)
note(event='staged',tree_sha=want[:12],files={f:v[:12] for f,v in fh.items()},env=ENV)
server=cloud()['networkEndpoints'][0]['ipAddress']
note(event='launched',hosts=[r.stdout.strip() for r in parallel(lambda i:f'rm -f {ROOT}/logs/bench-cb-check-{i}.log; nohup env {ENV} bash {D}/launch.sh {i} {server} >/dev/null 2>&1 </dev/null & echo started',45)])
deadline=time.time()+100*60;outcome='timeout';STALL_S=20*60;last=None;changed=time.time()
while time.time()<deadline:
    time.sleep(45)
    rows=parallel(lambda i:f'f={ROOT}/logs/bench-cb-check-{i}.log; grep -a -c \'"event": "done"\' $f; pgrep -u rebecca -f "[b]ench_cb_check.py" >/dev/null && echo alive || echo dead; grep -a -c \'^BENCH \' $f',45)
    lines=[r.stdout.split('\n') for r in rows]
    done=[x[0].strip()=='1' for x in lines];alive=[len(x)>1 and x[1].strip()=='alive' for x in lines];events=[x[2].strip() if len(x)>2 else '' for x in lines]
    if all(done):outcome='done';break
    if not any(alive):outcome='exited-without-done';break
    if events!=last:last=events;changed=time.time();note(event='progress',events_per_host=events)
    elif time.time()-changed>STALL_S:outcome='stalled';break
parallel('pkill -KILL -u rebecca -f "[b]ench_cb_check.py"; echo ok',45)
for i in range(8):
    scp_from(i,f'{ROOT}/logs/bench-cb-check-{i}.log',D/f'bench-{i}.log',120)
note(event='finished',outcome=outcome)
