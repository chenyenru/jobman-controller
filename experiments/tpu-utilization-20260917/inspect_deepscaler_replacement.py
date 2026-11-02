"""Read-only ownership probe for verified replacement 6421483276120766235."""
import json,time,shlex,subprocess
import setup_central_grpo as s
from central_platform import source
RID='europe-west4-v6e8-extra-20260914:0'
def main():
 db=s.Database();i=db.resource_observation_identity(RID);reader=s.ExactTpuReader();n=reader.describe(i)
 assert n['id']=='6421483276120766235' and n['state']=='READY' and i['accelerator']=='v6e-8' and i['zone']=='europe-west4-a'
 a=s.t._known_host_aliases(n,1,s.t.HOSTS)
 code=source().replace('96c58c5852a2f40e14252669314ebe02961ccb4be383af07756caaa8efcbe213','3a3e3fe10c115e242f0279df25ffb50447617b4efbf560981aa143cfcdc4cd4d')
 q={'index':0,'family':'vfio','devices_expected':8,'capacity_script_sha256':[]}
 try:w=json.loads(s.t.remote(n,a,0,'sudo -n python3 -c '+shlex.quote(code)+' '+shlex.quote(json.dumps(q)),60))
 except subprocess.CalledProcessError as e:w={'index':0,'error':e.stderr[-2000:]}
 c=reader.describe(i);r={'checked_at':time.time(),'resource_id':RID,'identity':i,'cloud_node_id':n['id'],'workers':[w],'physical_identity_rechecked':c['id']==n['id'] and c['networkEndpoints']==n['networkEndpoints'] and db.resource_observation_identity(RID)==i};r['verified_idle']=r['physical_identity_rechecked'] and w.get('device_idle') is True
 (s.P/'deepscaler-current-platform-check.json').write_text(json.dumps(r,indent=2)+'\n');print({k:v for k,v in w.items() if k!='processes'});print('verified_idle',r['verified_idle'])
if __name__=='__main__':main()
