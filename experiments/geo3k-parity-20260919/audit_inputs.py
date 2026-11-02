from pathlib import Path
import json,hashlib,importlib.metadata as md
from datasets import load_from_disk
from qwen3vl.grpo import data
from qwen3vl.utils import load_processor
R=Path('/home/rebecca/geo3k-parity-20260919');p=json.loads((R/'protocol.json').read_text())
processor=load_processor(str(R/'model'));processor.image_processor.max_pixels=262144
ds=load_from_disk(str(R/'dataset'))
row=data.PrepareGeo3K().map(ds['train'][0]);prompt=data.apply_chat_template(processor,row['question'],p['system_prompt'])
metadata=dict(template_sha256=hashlib.sha256(str(processor.chat_template).encode()).hexdigest(),dataset_fingerprints={s:ds[s]._fingerprint for s in ['train','test']},evaluator_sha256=hashlib.sha256((R/'source/qwen3vl/reward_fn/geo3k.py').read_bytes()).hexdigest(),versions={k:md.version(k) for k in ['jax','flax','mathruler','grain','transformers']},first_prompt=prompt,first_answer=row['label'])
(R/'input-audit.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata,indent=2))
