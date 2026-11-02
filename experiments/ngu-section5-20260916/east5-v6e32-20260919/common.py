import os,json,time,hashlib,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parent
BASE=R.parent
T=Path('/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5')
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,default=str));t.replace(p)
from topology import placement,resolved_protocol
def config():return resolved_protocol(json.loads((R/'protocol.json').read_text()),placement())
def phase(name,**kw):
 save(R/'progress.json',dict(phase=name,at=time.time(),**kw));print(name,json.dumps(kw),flush=True)
def api(path,payload=None,timeout=60):
 c=json.loads((R/'claim.json').read_text());body=json.dumps(payload).encode() if payload is not None else None
 req=urllib.request.Request('http://'+c['coordinator']+':18777'+path,data=body,headers={'Authorization':'Bearer '+c['claim_token'],'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as response:return json.load(response)
