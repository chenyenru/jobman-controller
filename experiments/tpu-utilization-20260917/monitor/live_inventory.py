"""Bounded Cloud TPU inventory, never GCS or historical scheduler slots."""
import json,sys,time,fcntl
from pathlib import Path
from urllib.request import Request
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_cloud_reader import ExactTpuReader,_request_json
ROOT=Path(__file__).resolve().parent.parent
ZONES=('asia-northeast1-b','europe-west4-a','us-central1-b','us-central2-b','us-east5-a','us-east5-b')
def refresh(max_age=300):
 path=ROOT/'live-tpu-inventory.json'
 old=json.loads(path.read_text()) if path.exists() else {}
 if time.time()-old.get('attempted_at',0)<max_age:return old
 with (ROOT/'live-tpu-inventory.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return old
  reader=ExactTpuReader();token=reader._token()
  def zone_read(zone):
   result={'zone':zone,'at':time.time(),'complete':False,'nodes':[],'requests':[]}
   deadline=time.monotonic()+45
   try:
    for kind,key in [('nodes','nodes'),('queuedResources','requests')]:
     cursor=None
     for page in range(20):
      if time.monotonic()>deadline:raise ValueError('Regional inventory deadline exceeded')
      query={'pageSize':10}
      if cursor:query['pageToken']=cursor
      raw=_request_json(Request('https://tpu.googleapis.com/v2alpha1/projects/vision-mix/locations/'+zone+'/'+kind+'?'+urlencode(query),headers={'Authorization':'Bearer '+token}),10)
      for item in raw.get(kind,[]):
       if 'rebecca' not in item['name'].split('/')[-1]:continue
       if key=='nodes':
        result[key].append({'name':item['name'].split('/')[-1],'id':item.get('id'),'type':item.get('acceleratorType'),'state':item.get('state'),'health':item.get('health'),'workers':len(item.get('networkEndpoints',[]))})
       else:
        specs=item.get('tpu',{}).get('nodeSpec',[])
        result[key].append({'name':item['name'].split('/')[-1],'state':item.get('state',{}).get('state'),'nodes':[{'name':x.get('nodeId'),'type':x.get('node',{}).get('acceleratorType')} for x in specs]})
      cursor=raw.get('nextPageToken')
      if not cursor:break
     else:raise ValueError('Cloud inventory pagination bound exhausted')
    result['complete']=True
   except Exception as e:
    prior=next((x for x in old.get('zones',[]) if x['zone']==zone and x.get('complete')),None)
    result={'zone':zone,'at':prior['at'] if prior else None,'complete':False,'error':str(e),'nodes':prior['nodes'] if prior else result['nodes'],'requests':prior['requests'] if prior else result['requests']}
   return result
  with ThreadPoolExecutor(max_workers=6) as pool:zones=list(pool.map(zone_read,ZONES))
  result={'attempted_at':time.time(),'project':'vision-mix','source':'Cloud TPU v2alpha1 nodes and queuedResources APIs','zones':zones,'complete':all(x['complete'] for x in zones)}
  tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(path);return result
if __name__=='__main__':
 r=refresh(0);print(json.dumps({'complete':r['complete'],'zones':[{'zone':x['zone'],'nodes':len(x['nodes']),'requests':len(x['requests']),'error':x.get('error')} for x in r['zones']]}))
