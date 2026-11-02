import json,shlex
from pathlib import Path
from replacement_transport import for_claim
R=Path(__file__).parent;t=for_claim(json.loads((R/'replacement-attempt.json').read_text())['run_id'])
code=r'''
import hashlib,json,pathlib,urllib.request,urllib.parse,time
from replacement_manifest import validate
R=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo')
def metadata(path):
 return urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/'+path,headers={'Metadata-Flavor':'Google'}),timeout=15).read()
assert metadata('instance/zone').decode().endswith('/europe-west4-a')
token=json.loads(metadata('instance/service-accounts/default/token'))['access_token']
def get(url):return urllib.request.urlopen(urllib.request.Request(url,headers={'Authorization':'Bearer '+token}),timeout=30).read()
bucket=json.loads(get('https://storage.googleapis.com/storage/v1/b/rebecca_europe_west4'))
assert bucket['location']=='EUROPE-WEST4'
name='ngu-sync-grpo/qwen3-4b-base-deepscaler-sync-grpo-20260917/step-00012/COMMITTED.json'
raw=get('https://storage.googleapis.com/storage/v1/b/rebecca_europe_west4/o/'+urllib.parse.quote(name,safe='')+'?alt=media')
receipt={'optimizer_step':12,'manifest_uri':'gs://rebecca_europe_west4/'+name,'manifest_sha256':'1545503b7e2f10c7fdefcbee3e2480cb135171482d1f303d3c1ef3a70325da87','protocol_hash':'d04e14dee8462e5af2af088ba318d1a1bbde861cdc572b05cc26ec4121ecceef'}
m=validate(raw,receipt,receipt['protocol_hash'])
result={'checked_at':time.time(),'region':bucket['location'],'manifest_sha256':hashlib.sha256(raw).hexdigest(),'optimizer_step':m['optimizer_step'],'files':len(m['files']),'total_bytes':sum(f['size'] for f in m['files']),'full_restore_verified':False}
(R/'replacement-staging/storage-check.json').write_text(json.dumps(result));print(json.dumps(result))
'''
command='cd /home/rebecca/ngu-section5-20260916/sync-grpo && python3 -c '+shlex.quote(code)
result=json.loads(t.ssh(command,timeout=120));(R/'replacement-staging/storage-check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
