"""Pinned HF SFT weights evaluated with the canonical held-out generator."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
REV = '13b2989cfe25464d0117d45b6980a166c69d2560'
MODEL = 'dureduck/gemma-3-1b-pt-PostTraining9.8K-SFT'
os.environ['ENABLE_DISTRIBUTED_INIT'] = '0'
os.environ['JAX_PLATFORMS'] = 'tpu'
sys.path.insert(0, str(ROOT))

def main():
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(MODEL, revision=REV))
    assert snapshot.name == REV
    local = ROOT / 'model'
    local.mkdir(exist_ok=True)
    for p in snapshot.iterdir():
        q = local / p.name
        if q.exists():
            continue
        if p.name == 'config.json':
            config = json.loads(p.read_text())
            if config.get('quantization_config') is None:
                config.pop('quantization_config', None)
            q.write_text(json.dumps(config))
        else:
            q.symlink_to(p.resolve(), target_is_directory=p.is_dir())
    # Only replace legacy optimizer-state loading with loading the published
    # inference checkpoint. Prompt construction and decoding remain unchanged.
    source = (ROOT / 'legacy_generate.py').read_text()
    start = source.index('    if args.base_model:\n', source.index('def main('))
    end = source.index('    observed_validation_sha =', start)
    source = source[:start] + source[end:]
    start = source.index('    training_config = ed.SFTConfig(')
    end = source.index('    gc.collect()', start)
    source = source[:start] + '    model.eval()\n' + source[end:]
    namespace = {'__name__': 'heldout_generator', '__file__': str(ROOT / 'legacy_generate.py')}
    exec(compile(source, 'heldout_generator', 'exec'), namespace)
    output = ROOT / 'output'
    args = ['--validation-parquet', str(ROOT/'validation.parquet'),
            '--model-dir', str(local), '--tokenizer-dir', str(local),
            '--checkpoint-dir', str(local), '--expected-checkpoint-step', '50',
            '--output-dir', str(output), '--run-id', 'gemma98k-heldout-sampled-k1-13b2989',
            '--learning-rate', '0.000025', '--replica', '1',
            '--do-sample', '--temperature', '1', '--repetition-penalty', '1.1',
            '--seed', '1234', '--generation-version', 'gemma98k-heldout-sampled-k1-v1']
    namespace['main'](args)
    from score import main as score
    score(['--validation-parquet', str(ROOT/'validation.parquet'),
           '--generations-jsonl', str(output/'generations.jsonl'), '--output-dir', str(output)])
    (output/'checkpoint-provenance.json').write_text(json.dumps({
        'model': MODEL, 'revision': REV, 'step': 50,
        'legacy_generator_sha256': hashlib.sha256((ROOT/'legacy_generate.py').read_bytes()).hexdigest(),
        'evaluator_sha256': hashlib.sha256((ROOT/'data/answers.py').read_bytes()).hexdigest(),
        'k': 1, 'expected_rows': 445}, indent=2))

if __name__ == '__main__':
    main()
