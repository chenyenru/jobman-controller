import sys,json,shlex,time
from pathlib import Path
sys.path.insert(0,'/home/rebecca/tpu-utilization-20260917')
import setup_central_grpo as s
from central_platform import source
ROOT=Path(__file__).parent
RID='europe-west4-a-v6e8-extra2-20260913:1'
db=s.Database();i=db.resource_observation_identity(RID);reader=s.ExactTpuReader();n=reader.describe(i)
assert n['id']=='1062440552879073175' and n['state']=='READY' and n['health']=='HEALTHY'
a=s.t._known_host_aliases(n,1,s.t.HOSTS)
q=dict(index=0,family='vfio',devices_expected=8,capacity_script_sha256=[])
try:
 w=json.loads(s.t.remote(n,a,0,'sudo -n python3 -c '+shlex.quote(source())+' '+shlex.quote(json.dumps(q)),60))
except Exception as e:
 print(type(e).__name__,str(e));raise
assert reader.describe(i)['id']==n['id'] and db.resource_observation_identity(RID)==i
result=dict(at=time.time(),resource_id=RID,identity=i,node_id=n['id'],worker=w)
(ROOT/'idle.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
