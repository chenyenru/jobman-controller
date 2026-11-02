import subprocess,json,pathlib,concurrent.futures
root=pathlib.Path('/home/rebecca/queue-recovery-20260914')
def read(zone):
 p=subprocess.run(['gcloud','compute','tpus','queued-resources','list','--project=vision-mix','--zone='+zone,'--format=json'],capture_output=True,text=True,timeout=150)
 if p.returncode:return {'zone':zone,'error':p.stderr}
 rows=json.loads(p.stdout);(root/('cloud-'+zone+'.json')).write_text(json.dumps(rows,indent=2))
 return {'zone':zone,'total':len(rows),'terminal':[{'name':r['name'].split('/')[-1],'state':r.get('state'),'tpu':r.get('tpu')} for r in rows if r.get('state',{}).get('state') in ['FAILED','SUSPENDED'] and r['name'].split('/')[-1].startswith('rebecca-')]}
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
 for r in pool.map(read,['us-east5-b','us-east5-a','us-central2-b','europe-west4-a','asia-northeast1-b']):print(json.dumps(r),flush=True)
