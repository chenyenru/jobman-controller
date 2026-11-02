"""Same sampled evaluation, changing only weights and model provenance."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SFT = Path('/home/rebecca/gemma98k-heldout-sampled-k1-13b2989')
source = (SFT/'run.py').read_text()
replacements = {
 "REV = '13b2989cfe25464d0117d45b6980a166c69d2560'": "REV = 'fcf18a2a879aab110ca39f8bffbccd5d49d8eb29'",
 "MODEL = 'dureduck/gemma-3-1b-pt-PostTraining9.8K-SFT'": "MODEL = 'google/gemma-3-1b-pt'",
 "'--tokenizer-dir', str(local)": "'--tokenizer-dir', '/home/rebecca/gemma98k-heldout-sampled-k1-13b2989/model'",
 "'--expected-checkpoint-step', '50'": "'--expected-checkpoint-step', '0'",
 "'--learning-rate', '0.000025', '--replica', '1'": "'--learning-rate', '0', '--replica', '0'",
 "'step': 50": "'step': 0",
 "'gemma98k-heldout-sampled-k1-13b2989'": "'gemma-base-heldout-sampled-k1-20260907'",
 "gemma98k-heldout-sampled-k1-v1": "gemma-base-heldout-sampled-k1-v1",
}
for old,new in replacements.items():
    assert old in source, old
    source=source.replace(old,new)
compile(source, 'base_evaluation', 'exec')
if '--validate' in sys.argv:
    print('Source adaptation validated')
    raise SystemExit(0)
for name in ['legacy_generate.py','validation.parquet','score.py','data','posttraining']:
    path=ROOT/name
    if not path.exists():
        path.symlink_to(SFT/name,target_is_directory=(SFT/name).is_dir())
exec(compile(source,'base_evaluation','exec'),{'__name__':'__main__','__file__':str(ROOT/'run.py')})
