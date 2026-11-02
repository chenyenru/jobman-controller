"""Prepare exact public SFT source revisions locally; no remote worker writes."""
import hashlib,json,subprocess,time,urllib.request
from pathlib import Path
r=Path('/home/rebecca/gsm8k-distilled-6144-20260916/sft-runtime-sources')
receipt={'started_at':time.time(),'remote_staged':False,'sources':{}}
maxtext=r/'maxtext';revision='cc79eb8b0172849875f9dd767946113dc9c40d28'
try:
 if not maxtext.exists():
  subprocess.run(['git','init',str(maxtext)],check=True,capture_output=True)
  subprocess.run(['git','-C',str(maxtext),'remote','add','origin','https://github.com/AI-Hypercomputer/maxtext.git'],check=True)
 if not (maxtext/'.git/HEAD').exists():raise RuntimeError('Unexpected source directory')
 subprocess.run(['git','-C',str(maxtext),'fetch','--depth=1','origin',revision],check=True,timeout=180)
 subprocess.run(['git','-C',str(maxtext),'checkout','--detach',revision],check=True,timeout=30)
 got=subprocess.check_output(['git','-C',str(maxtext),'rev-parse','HEAD'],text=True).strip();assert got==revision
 receipt['sources']['maxtext']={'path':str(maxtext),'revision':got}
 rev='c4ec573d29e4c3a3955b348256d464b119c8a6d1';url=f'https://codeload.github.com/google/tunix/zip/{rev}'
 target=r/f'tunix-{rev}.zip'
 if not target.exists():
  with urllib.request.urlopen(url,timeout=60) as response:raw=response.read(64*1024*1024+1)
  assert len(raw)<=64*1024*1024
  target.write_bytes(raw)
 receipt['sources']['tunix']={'path':str(target),'revision':rev,'source':url,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
except Exception as e:receipt['error']=str(e)
receipt['completed_at']=time.time();(r/'sources.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
