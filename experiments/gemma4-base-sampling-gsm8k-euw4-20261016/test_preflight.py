"""Registration preflight for the europe-west4 base-model GSM8K behavior sampling (run with pytest from this directory)."""
import hashlib, json, py_compile
from pathlib import Path

P = Path(__file__).parent
SRC = Path('/home/rebecca/gemma4-behavior-sampling-east5-20261009')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(v): return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
def manifest(): return json.loads((P / 'manifest' / ('protocol-' + (P / 'manifest' / 'current').read_text().strip() + '.json')).read_text())


def test_sources_compile():
    for f in ('controller.py', 'worker.py', 'remote_agent.py', 'behavior_sampling.py', 'restore_runtime.py'):
        py_compile.compile(str(P / f), doraise=True)


def test_manifest_and_code_pins():
    m = manifest()
    assert canonical(m) == (P / 'manifest' / 'protocol-v1.sha256').read_text().split()[0]
    assert m['code']['worker_sha256'] == sha(P / 'worker.py') and m['code']['behavior_sampling_sha256'] == sha(P / 'behavior_sampling.py')
    assert (P / 'behavior_sampling.py').read_bytes() == (SRC / 'behavior_sampling.py').read_bytes()   # sampling code unchanged
    v6 = json.loads((SRC / 'manifest' / 'protocol-v6.json').read_text())
    assert m['derived_from']['sha256'] == canonical(v6)
    for k in ('prompt', 'data', 'decoding', 'scoring', 'per_token_arrays', 'engine'):
        assert m[k] == v6[k], k
    assert {k: v for k, v in m['code'].items() if k != 'worker_sha256'} == {k: v for k, v in v6['code'].items() if k != 'worker_sha256'}


def test_subset_is_the_complement():
    s = json.loads((P / 'manifest' / 'subset.json').read_text())['gsm8k']['indices']
    east = json.loads((SRC / 'manifest' / 'subset.json').read_text())['gsm8k']['indices']
    assert s == sorted(s) and len(s) == 1119 and not set(s) & set(east) and set(s) | set(east) == set(range(1319))
    assert manifest()['subset']['sha256'] == sha(P / 'manifest' / 'subset.json') and manifest()['subset']['gsm8k'] == 1119


def test_checkpoint_and_storage_stay_in_europe():
    src = json.loads((P / 'sources' / 'base.json').read_text())
    m = manifest()['checkpoints']['base']
    assert src['region'] == 'europe-west4' and src['bucket'] == 'rebecca_europe_west4' and src['load_parameters_path'].startswith('gs://rebecca_europe_west4/')
    assert m['load_parameters_path'] == src['load_parameters_path'] and m['source_sha256'] == sha(P / 'sources' / 'base.json')
    assert src['restore_overrides'] == ['checkpoint_storage_use_ocdbt=false', 'checkpoint_storage_use_zarr3=false'] == m['restore_overrides']
    rb = json.loads((P / 'runtime-bundle.json').read_text())
    assert rb['uri'].startswith('gs://rebecca_europe_west4/') and rb['bucket_region'].upper() == 'EUROPE-WEST4'
    code = {f: (P / f).read_text() for f in ('controller.py', 'worker.py', 'remote_agent.py')}
    for f, t in code.items():
        assert "bucket('rebecca_east5')" not in t and "=='us-east5'" not in t, f
        assert 'huggingface_hub' not in t and 'hf_hub' not in t, f
    assert "PLACEMENTS={'v6e-8':('europe-west4-a',1,8)}" in code['controller.py'] and "CKPTS=['base']" in code['controller.py']
    assert "CKPT_KEYS={'base':['gsm8k']}" in code['controller.py'] and 'QUESTIONS=1119;' in code['controller.py']
    assert "region=='europe-west4'" in code['worker.py'] and "bucket('rebecca_europe_west4')" in code['worker.py']
    assert "P=pathlib.Path('/home/rebecca/" + P.name + "')" in code['remote_agent.py']
    assert "restore_overrides') or [])" in code['worker.py']
