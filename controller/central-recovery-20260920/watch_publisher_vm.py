import json,sys,time,subprocess,shlex
from pathlib import Path
C=Path(__file__).parent;kind=sys.argv[1];cfg=json.loads((C/'config.json').read_text());root=Path(cfg['workloads'][kind]['root']);spec=json.loads((root/'hf-relay-spec.json').read_text())
code="""import json,pathlib,subprocess
r=pathlib.Path('/home/rebecca/checkpoint-publisher')/KIND
p=r/'receipt.json';log=r/'publish.log'
x={'receipt':json.loads(p.read_text()) if p.exists() else None,'active':subprocess.run(['systemctl','is-active','--quiet','checkpoint-publish-'+KIND]).returncode==0,'tail':log.read_text()[-2000:] if log.exists() else ''}
print(json.dumps(x))
""".replace('KIND',repr(kind))
while True:
 p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','UserKnownHostsFile=/home/rebecca/.ssh/google_compute_known_hosts','-o','HostKeyAlias=compute.1644174128867104397','-i','/home/rebecca/.ssh/google_compute_engine','rebecca@34.186.233.150','python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=120)
 if p.returncode:
  print('Observation failed:',p.stderr[-300:],flush=True);time.sleep(30);continue
 x=json.loads(p.stdout);v={'at':time.time(),'active':x['active'],'tail':x['tail']};(root/'hf-publisher-vm-status.json').write_text(json.dumps(v,indent=2))
 if x['receipt']:
  r=x['receipt'];assert r['source']==spec['source'] and r['step']==spec['step'];f=root/'hf-recovery.json';tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2));tmp.replace(f);print('PUBLICATION_RECEIPT_COLLECTED',r['revision'],flush=True);break
 if not x['active']:raise RuntimeError('Remote publisher exited: '+x['tail'])
 print(x['tail'][-400:],flush=True);time.sleep(30)
