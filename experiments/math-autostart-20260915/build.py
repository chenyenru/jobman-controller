from pathlib import Path
import json,hashlib,shutil
A=Path(__file__).parent
Q=Path('/home/rebecca/math-transfer-20260915');G=Path('/home/rebecca/gemma4-math-transfer-20260915')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for family,source,runtime,ref in [('qwen',Q/'europe-sft','/home/rebecca/qwen35-gsm8k-eval-20260911',Q/'qwen-sft/protocol.json'),('gemma',G,'/home/rebecca/gemma4-math-runtime-20260915',G/'v4-base/protocol.json')]:
 d=A/family;d.mkdir(exist_ok=True);out=d/'bundle';out.mkdir(exist_ok=True)
 old=Q if family=='qwen' else G;root=str(d/'worker');mem=str(d/'memory');rt=str(d/'runtime')
 def adapt(s):
  return s.replace(str(old),root).replace(runtime,rt).replace('/dev/shm/qwen35-sft934-hf-20260915',mem).replace('/home/rebecca/gemma4-math-memory-20260915',mem)
 for n in ['test.json','selection.json','scoring_worker.py','scoring-versions.json','maxengine_qwen35.py','runtime-constraints.txt']:
  p=source/n if (source/n).exists() else old/n;shutil.copyfile(p,out/n)
 if family=='gemma':shutil.copyfile(G/'chat_template.jinja',out/'chat_template.jinja')
 name='eval_'+family+'.py';s=adapt((source/name).read_text())
 # Keep W&B authentication on the controller. Worker writes the same local metrics.
 start=s.index(' run=wandb.init(');end=s.index('\n atomic(out/\'wandb.json\'',start)
 s=s[:start]+" from local_run import LocalRun\n run=LocalRun()"+s[end:]
 # A new placement must actually generate a smoke batch even with cached production.
 s=s.replace("out=ROOT/('","out=ROOT/('")
 prefix=family+"-"
 s=s.replace("out=ROOT/('"+prefix+"'+variant);out.mkdir(exist_ok=True)","out=ROOT/('"+prefix+"'+variant+('-smoke' if '--smoke' in sys.argv else ''));out.mkdir(exist_ok=True)")
 if family=='qwen':
  anchor=" protocol['protocol_hash']=canonical(protocol)"
  s=s.replace(anchor," import importlib.metadata,platform\n protocol['runtime_versions']={n:importlib.metadata.version(n) for n in ['jax','jaxlib','libtpu','flax','orbax-checkpoint','tensorstore','transformers','torch','numpy','omegaconf','huggingface-hub','wandb','google-jetstream']}\n protocol['python_version']=platform.python_version()\n protocol['kv_cache_dtype']='bfloat16'\n protocol['kvcache_source_sha256']=sha(RUNTIME/'maxtext/src/maxtext/inference/kvcache.py')\n"+anchor)
 (out/name).write_text(s)
 (out/'local_run.py').write_text("import json\nfrom pathlib import Path\nclass LocalRun:\n def __init__(self):\n  x=json.loads(Path("+repr(root+'/logging.json')+").read_text());self.url=x['url'];self.id=x['id'];self.project='math-transfer';self.summary={}\n def log(self,x):pass\n def finish(self):pass\n")
 s=adapt((G/'runtime_only.sh').read_text());s=s.replace('uv venv --python 3.12 ', 'uv venv --python 3.12.14 ');s=s.replace('"$U" venv --python 3.12 ', '"$U" venv --python 3.12.14 ')
 # Gemma source uses its own root/runtime even for Qwen.
 s=s.replace(str(G),root).replace('/home/rebecca/gemma4-math-runtime-20260915',rt)
 (out/'runtime_only.sh').write_text(s)
 s=adapt((source/('download_checkpoint.py' if family=='qwen' else 'download.py')).read_text())
 if family=='qwen':s+='\n(R/".hf-token").unlink(missing_ok=True)\n'
 (out/'download.py').write_text(s)
 tracker=(G/'setup_tracker.py').read_text().replace(str(G),root);(out/'setup_tracker.py').write_text(tracker)
 s=adapt((source/'wrapper.py').read_text())
 if family=='qwen':
  # Original Qwen wrapper reads credentials from the home netrc.
  pass
 s=s.replace("WANDB_MODE='online'","WANDB_MODE='disabled'")
 lines=s.splitlines();lines=[l for l in lines if not ('netrc.netrc(' in l or "env['WANDB_API_KEY']" in l)]
 s='\n'.join(lines)+'\n'
 s=s.replace("p=ROOT/('"+prefix+"'+variant)/'progress.json'","p=ROOT/('"+prefix+"'+variant+('-smoke' if mode=='smoke' else ''))/'progress.json'")
 s=s.replace("out=ROOT/('"+prefix+"'+variant)","out=ROOT/('"+prefix+"'+variant+('-smoke' if mode=='smoke' else ''))")
 s=s.replace("smoke=json.loads((out/'smoke-reviewed.json').read_text())","smoke=json.loads((ROOT/('"+prefix+"'+variant+'-smoke')/'smoke-reviewed.json').read_text())")
 (out/'wrapper.py').write_text(s)
 setup='#!/bin/bash\nset -euo pipefail\numask 077\nR='+root+'\nT='+rt+'\nM='+mem+'\n'
 setup+='python3 - <<\'MOUNT\'\nimport pathlib,subprocess,os\np=pathlib.Path('+repr(mem)+');p.mkdir(parents=True,exist_ok=True)\nif subprocess.run(["mountpoint","-q",str(p)]).returncode!=0:\n assert not any(p.iterdir()),"Nonempty staging directory"\n subprocess.run(["sudo","-n","mount","-t","tmpfs","-o",f"size=160G,mode=700,uid={os.getuid()},gid={os.getgid()}","math-sft-staging",str(p)],check=True)\nMOUNT\n'
 setup+='bash "$R/runtime_only.sh"\n"$T/.venv/bin/python" "$R/download.py"\n'
 if family=='gemma':setup+='cd "$T/maxtext"\nJAX_PLATFORMS=cpu "$T/.venv/bin/python" -u -m maxtext.checkpoint_conversion.to_maxtext src/maxtext/configs/base.yml model_name=gemma4-26b use_multimodal=false scan_layers=false skip_jax_distributed_system=true base_output_directory="$M/native" --hf_model_path="$M/hf" --lazy_load_tensors=true --save_dtype=bfloat16 --simulated_cpu_devices_count=4\n'
 (out/'setup.sh').write_text(setup)
 reference=json.loads(ref.read_text());(d/'reference-protocol.json').write_text(json.dumps(reference,indent=2)+'\n')
 job={'family':family,'experiment':'qwen35-sft934-math500-transfer-europe-20260915' if family=='qwen' else 'gemma4-sft-math500-v4-20260915','accelerator':'v6e-8' if family=='qwen' else 'v4-8','devices':8 if family=='qwen' else 4,'root':root,'runtime':rt,'memory':mem,'wandb_id':family+'-sft-math500-autoresume-20260915','checkpoint':{'repo':'dureduck/qwen3.5-35b-a3b-gsm8k-sft-step934' if family=='qwen' else 'dureduck/gemma-4-26b-a4b-gsm8k-sft-step233','revision':'549b74c9a5e67dd7d864bffd33d579278ffb19fe' if family=='qwen' else '186f7e3348822f36e1d13357c1f9432da752bf47','step':934 if family=='qwen' else 233},'evaluator_sha256':sha(out/name),'assets':{p.name:sha(p) for p in out.iterdir() if p.is_file()},'reference_protocol_hash':reference['protocol_hash']}
 (d/'job.json').write_text(json.dumps(job,indent=2)+'\n')
