from ops import *
import sys
sys.path.insert(0,'/home/rebecca/repo/jobman')
from jobman.database import Database
from jobman.external import ExternalRuns
D=Database();S=ExternalRuns(D);c=json.loads((R/'claim.json').read_text());p=json.loads((R/'protocol-v1.json').read_text())
assert D.resource_observation_identity(RID)['tpu_name']==TPU
assert next(x for x in S.rows() if x['run_id']==c['run_id'])['state'] in ['RUNNING','UNKNOWN','LAUNCHING']
assert json.loads(ssh('cat '+str(R/'prepare-status.json')))['phase']=='PREPARED'
files={'wrapper.py':(R/'wrapper.py').read_text(),'claim.json':json.dumps(c),'launch-approved.json':json.dumps({'protocol_hash':p['protocol_hash'],'authorization':'User requested base evaluation; protocol disclosed before launch'})}
ssh('python3 -c '+shlex.quote("import pathlib,json,sys;r=pathlib.Path('/home/rebecca/ngu-section5-20260916')\nfor n,s in json.load(sys.stdin).items():(r/n).write_text(s)"),input=json.dumps(files))
# Checkpoint committed before starting; unit name and mkdir make dispatch single-use.
print(ssh('test -f '+str(R/'checkpoint/0/items/_METADATA')+' && mkdir '+str(R/'launch-once')+' && sudo -n systemd-run --uid=rebecca --setenv=HOME=/home/rebecca --unit=ngu-base-worker-20260916 --property=LimitNOFILE=65536 --property=LimitMEMLOCK=infinity /usr/bin/python3 '+str(R/'wrapper.py')))
save(R/'launch-receipt.json',{'at':time.time(),'run_id':c['run_id'],'protocol_hash':p['protocol_hash'],'phase':'PROCESS_DISPATCHED'})
