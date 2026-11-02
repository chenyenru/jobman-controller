"""Restore only the pinned private runtime within Europe-west4."""
import sys,json,pathlib,subprocess,urllib.request,hashlib
q=json.load(sys.stdin);uri=q['uri'];assert uri.startswith('gs://rebecca_europe_west4/afterpretraining/evaluation-runtime/gemma4-cachefix-20260919/') and q['bucket_region'].upper()=='EUROPE-WEST4'
zone=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})).read().decode().split('/')[-1]
location=subprocess.check_output(['gcloud','storage','buckets','describe','gs://rebecca_europe_west4','--format=value(location)'],text=True,timeout=30).strip().upper();assert zone.rsplit('-',1)[0]=='europe-west4' and location=='EUROPE-WEST4'
p=pathlib.Path('/home/rebecca/gemma4-base-sampling-gsm8k-euw4-20261016');p.mkdir(exist_ok=True);f=p/'runtime-download.tar.gz'
def file_sha256(path):
 digest=hashlib.sha256()
 with path.open('rb') as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b''):
   digest.update(chunk)
 return digest.hexdigest()
if not f.exists() or file_sha256(f)!=q['sha256']:
 subprocess.run(['gcloud','storage','cp',uri+'#'+str(q['generation']),str(f)],check=True,timeout=900)
assert file_sha256(f)==q['sha256']
subprocess.run(['tar','-C','/home/rebecca','-xzf',str(f)],check=True,timeout=300)
pathlib.Path('/home/rebecca/gemma4-cot6144-eval-runtime/maxtext/.source-revision').write_text('cc79eb8b0172849875f9dd767946113dc9c40d28\n')
f.unlink();print('PINNED_RUNTIME_RESTORED')
