"""CPU only: real (non-pad) prompt token count of every Geo3K train question, as the rollout encodes it."""
import json,sys
from pathlib import Path
R=Path('/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from qwen3vl.grpo import data
from qwen3vl.grpo import config as config_lib
from qwen3vl.utils import load_processor
CONFIG=config_lib.load_config(['--config',str(R/'config-train.yaml'),'--set','logging.wandb_enabled=false'])
processor=load_processor(CONFIG.model_id)
size=processor.image_processor.size;size['longest_edge']=CONFIG.max_image_pixels;processor.image_processor.max_pixels=CONFIG.max_image_pixels
ds=data._load_hf_dataset(CONFIG.dataset_id,sys.argv[2])
out={}
for i in range(len(ds)):
    row=data.PrepareGeo3K().map(dict(ds[i]))
    p=data.apply_chat_template(processor,row['question'],CONFIG.system_prompt)
    enc=processor(text=[p],images=[row['image']],return_tensors='np')
    out[i]=int(enc['input_ids'].shape[1])
json.dump(out,open(sys.argv[1],'w'))
v=sorted(out.values());print('n',len(v),'min',v[0],'median',v[len(v)//2],'p99',v[int(.99*len(v))],'max',v[-1])
