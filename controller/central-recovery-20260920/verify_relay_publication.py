import json,sys,time
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
C=Path(__file__).parent
items=[('/home/rebecca/geo3k-parity-20260919',16),('/home/rebecca/ngu-section5-20260916/east5-v6e32-20260919',35)]
api=HfApi();verified=[]
for root,step in items:
 p=Path(root)/'hf-recovery.json'
 if not p.exists():print('PENDING',root,flush=True);sys.exit(2)
 r=json.loads(p.read_text());assert r['step']==step
 info=api.repo_info(r['repo'],revision=r['revision'],timeout=30);assert not info.private
 fs=api.get_paths_info(r['repo'],[r['path'],r['path']+'.json'],revision=r['revision']);assert len(fs)==2
 f=next(f for f in fs if f.path==r['path']);assert f.size==r['bytes'] and f.lfs.sha256==r['sha256']
 meta=json.loads(Path(hf_hub_download(r['repo'],r['path']+'.json',revision=r['revision'])).read_text());assert meta['source']==r['source'] and meta['sha256']==r['sha256'] and meta['bytes']==r['bytes']
 verified.append({'repo':r['repo'],'step':step,'revision':r['revision'],'bytes':r['bytes'],'sha256':r['sha256'],'url':f"https://huggingface.co/{r['repo']}/tree/{r['revision']}/recovery/step-{step:06d}"})
result={'phase':'BOTH_PUBLICATIONS_VERIFIED','at':time.time(),'checkpoints':verified}
p=C/'publication-complete.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(p);print(json.dumps(result),flush=True)
