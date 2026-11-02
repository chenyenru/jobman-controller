import json,os
from pathlib import Path
from huggingface_hub import snapshot_download,HfApi
R=Path('/home/rebecca/math-autostart-20260915/gemma/worker')
x=json.loads((R/'run-identity.json').read_text());v=x['variant']
repo='google/gemma-4-26B-A4B' if v=='base' else 'dureduck/gemma-4-26b-a4b-gsm8k-sft-step233'
rev='24548b62aa021d562695c04aaf7758a1ea47990b' if v=='base' else '186f7e3348822f36e1d13357c1f9432da752bf47'
token=(R/'.hf-token').read_text().strip()
info=HfApi(token=token).model_info(repo,revision=rev);assert info.sha==rev
snapshot_download(repo,revision=rev,token=token,local_dir='/home/rebecca/math-autostart-20260915/gemma/memory/hf',allow_patterns=['*.json','*.safetensors','*.model','*.jinja','*.txt'])
(R/'download-ready.json').write_text(json.dumps({'repo':repo,'revision':rev,'path':'/home/rebecca/math-autostart-20260915/gemma/memory/hf'}))
(R/'.hf-token').unlink()
