import json,os,time,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
BASE=R.parent
T=Path('/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5')
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,default=str));t.replace(p)
def phase(name,**kw):
 save(R/'progress.json',dict(phase=name,at=time.time(),**kw));print(name,json.dumps(kw),flush=True)
def config():return json.loads((R/'protocol.json').read_text())
