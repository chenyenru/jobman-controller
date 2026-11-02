"""Registration preflight for gemma4-behavior-scoring-east5-20261016 (python -m pytest -q test_preflight.py). No network."""
import hashlib, json, py_compile, re
from pathlib import Path
P = Path(__file__).parent
SAMPLING = Path('/home/rebecca/gemma4-behavior-sampling-east5-20261009')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(v): return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
def manifest():
    v = (P / 'manifest' / 'current').read_text().strip(); return v, json.loads((P / 'manifest' / f'protocol-{v}.json').read_text())
SCORERS = ['base', 'sft80', 'sft160', 'sft233', 'rl153', 'sftrl73', 'rl0_233']

def test_required_files():
    v, _ = manifest()
    for f in ['controller.py', 'score_worker.py', 'remote_agent.py', 'east_stage.py', 'bootstrap_east.py', 'make_manifest.py', 'register.py', 'README.md',
              'manifest/current', f'manifest/protocol-{v}.json', f'manifest/protocol-{v}.sha256', 'manifest/subset.json', 'manifest/rollouts-index.json',
              *[f'sources/{c}.json' for c in SCORERS], 'reference/gsm8k/protocol.json', 'reference/math500/protocol.json',
              '/home/rebecca/controller/central-recovery-20260920/instance_retry.py']:   # the tokenizer is staged on the TPU hosts, not here
        assert (P / f).exists(), f

def test_compiles():
    for f in ['controller.py', 'score_worker.py', 'remote_agent.py', 'east_stage.py', 'bootstrap_east.py', 'make_manifest.py', 'register.py']:
        py_compile.compile(str(P / f), doraise=True)

def test_manifest_and_code():
    v, m = manifest()
    assert canonical(m) == (P / 'manifest' / f'protocol-{v}.sha256').read_text().strip()
    assert m['code']['score_worker_sha256'] == sha(P / 'score_worker.py'), 'score_worker.py changed: write a new manifest version'
    sm = json.loads((SAMPLING / 'manifest' / 'protocol-v6.json').read_text())
    for k in ('attention_sha256', 'attention_op_sha256', 'engine_sha256', 'maxengine_sha256', 'inference_utils_sha256'):
        assert m['code'][k] == sm['code'][k], k
    assert m['rollouts']['sampling_manifest_sha256'] == canonical(sm) and m['rollouts']['subset_sha256'] == sha(P / 'manifest' / 'subset.json') == sha(SAMPLING / 'manifest' / 'subset.json')
    assert m['rollouts']['rollouts_index_sha256'] == sha(P / 'manifest' / 'rollouts-index.json')

def test_rollouts_match_sampling_results():
    idx = json.loads((P / 'manifest' / 'rollouts-index.json').read_text())
    assert len(idx) == 20
    for s, refs in idx.items():
        gen, key = s.split('.')
        orig = [r for r in json.loads((SAMPLING / 'results' / gen / key / 'result-refs.json').read_text()) if r.get('uri') and r.get('indexes')]
        assert [(r['object'], int(r['generation']), r['sha256']) for r in refs] == [(r['object'], int(r['generation']), r['sha256']) for r in orig], s
        assert all(r['object'].startswith('afterpretraining/evaluations/gemma4-behavior-sampling-east5-20261009/') for r in refs)
        assert sorted(i for r in refs for i in r['indexes']) == sorted(json.loads((P / 'manifest' / 'subset.json').read_text())[key.replace('_rl', '')]['indices'])

def test_scorers_region_local():
    _, m = manifest()
    assert sorted(m['scorers']) == sorted(SCORERS)
    for c in SCORERS:
        s = json.loads((P / 'sources' / f'{c}.json').read_text())
        assert s['region'] == 'us-east5' and s['bucket'] == 'rebecca_east5' and s['load_parameters_path'].startswith('gs://rebecca_east5/afterpretraining/')
        assert m['scorers'][c]['source_sha256'] == sha(P / 'sources' / f'{c}.json') and m['scorers'][c]['load_parameters_path'] == s['load_parameters_path']
        assert s['checkpoint_tree_prefix'] == ('base' if c in ('rl153', 'sftrl73', 'rl0_233') else None)

def test_controller_scope():
    t = (P / 'controller.py').read_text()
    assert "E='gemma4-behavior-scoring-east5-20261016'" in t and "CKPTS=['base','sft80','sft160','sft233','rl153','sftrl73','rl0_233']" in t
    assert "PLACEMENTS={'v5p-64':('us-east5-a',8,4),'v5p-32':('us-east5-a',4,4),'v5p-16':('us-east5-a',2,4)}" in t   # v5p only
    assert 'gemma-minishard-' not in t and "'evaluate.py':(P/'score_worker.py')" in t
    for f in ('controller.py', 'score_worker.py', 'remote_agent.py'):
        s = (P / f).read_text(); assert 'huggingface_hub' not in s and 'hf_hub' not in s, f
    a = (P / 'remote_agent.py').read_text()
    assert "P=pathlib.Path('/home/rebecca/gemma4-behavior-scoring-east5-20261016')" in a and "'gemma4-behavior-scoring'" in a and 'gemma-scoring-' in a
    w = (P / 'score_worker.py').read_text()
    assert "return_prompt_logp=True" in w and "E='gemma4-behavior-scoring-east5-20261016'" in w and 'SCORING CHECK FAILED' in w
    assert re.search(r"assert TASK\['region'\]=='us-east5'", w) and "b.location.upper()=='US-EAST5'" in w

def test_priority_order():
    import sys; sys.path.insert(0, str(P))
    import controller as C
    C.state = {'workers': {}}
    ph = [C.phase(t['ck'], t['dataset']) for t in C.tasks()]
    assert ph == sorted(ph) and ph[0] == 0 and len(ph) == 7 * 20 * 200
    assert all(t['ck'] == 'base' for t in C.tasks() if C.phase(t['ck'], t['dataset']) == 0)
    L = C.layout('v5p-16'); assert (L['parts'], L['devices'], L['ep'], L['tp'], L['fsdp'], L['batch'], L['job_questions']) == (2, 4, 2, 2, 1, 2, 64), L
    C.state = {'workers': {}, 'disabled_accelerators': {'v5p-16:single-host': {}}}   # canary failed -> whole-slice fallback
    L = C.layout('v5p-16'); assert (L['parts'], L['devices'], L['ep'], L['tp']) == (1, 8, 4, 2), L
