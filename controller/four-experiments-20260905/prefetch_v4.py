"""Prepare public checkpoints on existing central2 workers using local code.

Only operational CLI instructions are sent over SSH. No GCS object, model,
dataset, environment, or code archive is copied between regions.
"""
from pathlib import Path
import shlex
import subprocess

TARGETS=[
 ('rebecca-jobman-qwen3vl-visualprobe-v4x5-track-20260902-1',20,'3fe7c5882eb3b978b1b1fae021a1f8a0186e5654'),
 ('rebecca-jobman-qwen3vl-visualprobe-v4x5-track-20260902-4',40,'1dae65b0c77415649320b8e1cef1f1adc8173cac'),
]
ADAPT=r'''
import argparse, importlib.util, json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
root=Path('/home/rebecca/four-experiments-20260905/olmo')/f'step-{STEP}'
root.mkdir(parents=True,exist_ok=True)
assert subprocess.check_output(['findmnt','-T',str(root),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
assert urllib.request.urlopen(req,timeout=10).read().decode().endswith('/us-central2-b')
assert shutil.disk_usage(root).free>16*1024**3
for name in ['HF_TOKEN','HUGGING_FACE_HUB_TOKEN']:os.environ.pop(name,None)
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
os.environ['HF_HUB_ETAG_TIMEOUT']='60';os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120'
source=Path('/home/rebecca/olmo3-step118-aime2225-v4-20260904/prefetch_model.py')
spec=importlib.util.spec_from_file_location('regional_prefetch',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
add=argparse.ArgumentParser.add_argument
def argument(self,*names,**kwargs):
    if '--step' in names:kwargs['choices']=(20,40,80,118)
    return add(self,*names,**kwargs)
argparse.ArgumentParser.add_argument=argument
info=m.HfApi.model_info
def public_info(self,*a,**kw):
    kw['token']=False
    result=info(self,*a,**kw)
    assert result.private is False and result.sha==REVISION
    m.EXPECTED_MODEL_BYTES[STEP]=sum(int(s.size or 0) for s in result.siblings if s.rfilename.startswith('model/'))
    return result
m.HfApi.model_info=public_info
download=m.hf_hub_download
def public_download(*a,**kw):
    kw['token']=False
    return download(*a,**kw)
m.hf_hub_download=public_download
sys.argv=['prefetch','--repo',f'dureduck/Olmo-3-7B-PostTraining8K-SFT-step-{STEP}','--revision',REVISION,'--step',str(STEP),'--root',str(root)]
for attempt in range(5):
    try:
        m.main();print('PUBLIC_CHECKPOINT_READY',flush=True);break
    except Exception:
        if attempt==4:raise
        import traceback;traceback.print_exc();time.sleep(60)
'''

def main():
    for tpu,step,revision in TARGETS:
        state=subprocess.check_output(['gcloud','compute','tpus','tpu-vm','describe',tpu,
            '--project=vision-mix','--zone=us-central2-b','--format=value(state)'],text=True).strip()
        assert state=='READY',(tpu,state)
        root=f'/home/rebecca/four-experiments-20260905/olmo/step-{step}'
        code=f'STEP={step!r};REVISION={revision!r}\n'+ADAPT
        command=(f'mkdir -p {root}\nnohup flock -n {root}/prefetch.lock '
            '/home/rebecca/.venvs/posttraining8k-sft/bin/python -u -c '+shlex.quote(code)+
            f' >>{root}/prefetch.log 2>&1 </dev/null &')
        subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',tpu,'--project=vision-mix',
            '--zone=us-central2-b','--worker=0','--command='+command],check=True)
        print('PREFETCH_REQUESTED',tpu,step,flush=True)

if __name__=='__main__':main()
