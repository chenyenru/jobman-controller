import hashlib,importlib.metadata as m,json,pathlib
R=pathlib.Path(__file__).parent
p=json.loads((R/'protocol.json').read_text())
for name,version in p['runtime_versions'].items():
 if m.version(name)!=version:raise ValueError('Runtime version differs: '+name)
T=pathlib.Path('/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5/maxtext')
for path,digest in p['backend_source_hashes'].items():
 if hashlib.sha256((T/path).read_bytes()).hexdigest()!=digest:raise ValueError('Backend source differs: '+path)
print('PINNED_RUNTIME_VALIDATED_CPU_ONLY',flush=True)
