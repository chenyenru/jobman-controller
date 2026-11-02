"""Which image processor does our pipeline use, and do its pixel values match HF slow/fast?"""
import json,os,sys
from pathlib import Path
os.environ.setdefault('JAX_PLATFORMS','cpu')
import numpy as np
from PIL import Image
R=Path(sys.argv[1]);OUT=Path(sys.argv[2])
from qwen3vl.grpo import config as config_lib
from qwen3vl import model as model_lib
from qwen3vl.utils import load_processor,encode_batch
CONFIG=config_lib.load_config(['--config',str(R/'config-train.yaml'),'--set','logging.wandb_enabled=false'])
processor=load_processor(CONFIG.model_id)
size=processor.image_processor.size;size['longest_edge']=CONFIG.max_image_pixels;processor.image_processor.max_pixels=CONFIG.max_image_pixels
print('our image processor:',type(processor.image_processor).__name__)
vcfg=model_lib.ModelConfig.qwen3vl_8b().vision_config
for i in range(json.loads((OUT/'meta.json').read_text())['n']):
    enc=encode_batch(processor,[(OUT/f'prompt-{i}.txt').read_text()],[[Image.open(OUT/f'image-{i}.png').convert('RGB')]],vcfg=vcfg,max_length=4096,padding=False,truncation=False)
    ours=np.asarray(enc.pixel_values,np.float32)
    for pre in ('hf','hfslow'):
        f=OUT/f'{pre}-{i}.npz'
        if f.exists():
            h=np.load(f)
            if 'pixel_values' in h:
                hv=h['pixel_values'];print(f'example {i} vs {pre}: shapes {ours.shape} {hv.shape} max|d| {np.abs(ours-hv).max() if ours.shape==hv.shape else "shape mismatch"}')
