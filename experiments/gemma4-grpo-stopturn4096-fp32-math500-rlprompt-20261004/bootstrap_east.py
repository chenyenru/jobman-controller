"""Replay the pinned evaluator runtime from controller-staged sources."""
import hashlib,json,os,pathlib,subprocess,time,urllib.request
P=pathlib.Path(__file__).parent
RT=pathlib.Path('/home/rebecca/gemma4-cot6144-eval-runtime')
DATA=pathlib.Path('/home/rebecca/gemma4-cot6144-eval-20260919')

def run(phase,args,timeout=1200):
 status=P/'east-bootstrap-status.json';tmp=status.with_suffix('.tmp')
 tmp.write_text(json.dumps(dict(phase=phase,at=time.time())));tmp.replace(status)
 subprocess.run(args,check=True,timeout=timeout)

def main():
 zone=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'}),timeout=10).read().decode().split('/')[-1]
 assert zone.rsplit('-',1)[0] in ['us-east5','us-central1','europe-west4']
 from install_interpreter import install
 from replay_bootstrap import requirements
 python=install(P/'python-3.12.14.tar.gz',DATA/'worker-staging/python-3.12.14','3e7d9ea504d4e1ac310a5a7599ab801a21d65c36f20ee75006e366d61ca0f5e5')
 uv=str(P/'uv');assert subprocess.check_output([uv,'--version'],text=True).split()[:2]==['uv','0.12.15']
 prov=json.loads((P/'runtime-installed-provenance.json').read_text());pins=requirements(prov)
 reference=json.loads((P/'reference-protocol.json').read_text())
 packages=dict(line.split('==',1) for line in pins.splitlines());packages.update(reference['versions'])
 pins='\n'.join(name+'=='+version for name,version in sorted(packages.items()))+'\n'
 req=P/'requirements-east.txt';req.write_text('\n'.join(x for x in pins.splitlines() if not x.startswith(('torch==','torchvision==','google-jetstream==')))+'\n')
 py=str(RT/'venv/bin/python')
 if not pathlib.Path(py).exists():run('CREATE_VENV',[uv,'venv','--python',python,str(RT/'venv')])
 run('INSTALL_PACKAGES',[uv,'pip','install','--python',py,'--no-deps','-r',str(req)])
 run('INSTALL_CPU_TORCH',[uv,'pip','install','--python',py,'--no-deps','--index-url','https://download.pytorch.org/whl/cpu',*[x for x in pins.splitlines() if x.startswith(('torch==','torchvision=='))]])
 run('INSTALL_SOURCES',[uv,'pip','install','--python',py,'--no-deps','-e',str(RT/'maxtext'),'google-tunix @ https://github.com/google/tunix/archive/c4ec573d29e4c3a3955b348256d464b119c8a6d1.zip','google-jetstream @ https://github.com/AI-Hypercomputer/JetStream/archive/29329e8e73820993f77cfc8efe34eb2a73f5de98.zip'])
 patch=pathlib.Path(subprocess.check_output([py,'-c',"import importlib.util;print(importlib.util.find_spec('tunix').submodule_search_locations[0]+'/sft/sharding_utils.py')"],text=True).strip())
 raw=(P/'sharding_utils.py').read_bytes();assert hashlib.sha256(raw).hexdigest()==prov['sharding_sha256'];patch.write_bytes(raw)
 run('INSTALL_SCORER',[uv,'pip','install','--python',py,'--target',str(DATA/'scoring-deps'),'--no-deps','math-verify==0.9.0','latex2sympy2-extended==1.11.0','antlr4-python3-runtime==4.13.2','sympy==1.14.0','mpmath==1.3.0'])
 os.environ['JAX_PLATFORMS']='cpu'
 run('VERIFY_IMPORT',[py,'-c',"import sys;sys.path.insert(0,'"+str(RT/'maxtext/src')+"');from maxtext.inference.offline_engine import OfflineEngine"])
 actual=json.loads(subprocess.check_output([py,'-c',"import importlib.metadata as m,json;print(json.dumps({d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()}))"],text=True))
 reference=json.loads((P/'reference-protocol.json').read_text())
 for name,version in reference['versions'].items():assert actual.get(name)==version,(name,actual.get(name),version)
 for path,key in [('layers/attentions.py','attention_sha256'),('layers/attention_op.py','attention_op_sha256'),('inference/offline_engine.py','engine_sha256'),('inference/maxengine/maxengine.py','maxengine_sha256')]:
  assert hashlib.sha256((RT/'maxtext/src/maxtext'/path).read_bytes()).hexdigest()==reference[key],path
 (RT/'maxtext/.source-revision').write_text('cc79eb8b0172849875f9dd767946113dc9c40d28\n')
 (P/'runtime-staged.json').write_text(json.dumps(dict(complete=True,region=zone.rsplit('-',1)[0],at=time.time())))
if __name__=='__main__':main()
