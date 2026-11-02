"""Registration preflight for the us-east5 helper of the base-model GSM8K behavior sampling (run with pytest from this directory)."""
import hashlib, json, py_compile, sys
from pathlib import Path

P = Path(__file__).parent
EU = Path('/home/rebecca/gemma4-base-sampling-gsm8k-euw4-20261016')
ES = Path('/home/rebecca/gemma4-behavior-sampling-east5-20261009')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(v): return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def test_compile():
    for f in ('controller.py', 'worker.py', 'remote_agent.py', 'behavior_sampling.py', 'east_stage.py', '../base_sampling_coord.py'):
        py_compile.compile(str(P / f), doraise=True)


def test_same_protocol_as_europe_except_site():
    m = json.loads((P / 'manifest/protocol-v1.json').read_text()); eu = json.loads((EU / 'manifest/protocol-v1.json').read_text())
    assert canonical(m) == (P / 'manifest/protocol-v1.sha256').read_text().split()[0] and m['derived_from']['sha256'] == canonical(eu)
    for k in ('prompt', 'data', 'decoding', 'scoring', 'per_token_arrays', 'engine', 'subset'):
        assert m[k] == eu[k], k
    assert (P / 'manifest/subset.json').read_bytes() == (EU / 'manifest/subset.json').read_bytes()
    assert (P / 'behavior_sampling.py').read_bytes() == (EU / 'behavior_sampling.py').read_bytes() == (ES / 'behavior_sampling.py').read_bytes()
    assert m['code']['worker_sha256'] == sha(P / 'worker.py')
    w, we = (P / 'worker.py').read_text(), (EU / 'worker.py').read_text()
    norm = lambda t: t.replace('rebecca_europe_west4', 'B').replace('rebecca_east5', 'B').replace('EUROPE-WEST4', 'L').replace('US-EAST5', 'L') \
        .replace("'europe-west4'", "'R'").replace("'us-east5'", "'R'").replace(EU.name, 'E').replace(P.name, 'E')
    assert norm(w).split('\n')[3:] == norm(we).split('\n')[3:]   # only name, region and bucket differ


def test_us_east5_only():
    src = json.loads((P / 'sources/base.json').read_text())
    assert src['region'] == 'us-east5' and src['bucket'] == 'rebecca_east5' and src['restore_overrides'] == []
    assert src['load_parameters_path'] == json.loads((ES / 'sources/base.json').read_text())['load_parameters_path']
    c = (P / 'controller.py').read_text()
    assert "PLACEMENTS={'v6e-64':('us-east5-b',16,4),'v6e-32':('us-east5-b',8,4),'v6e-8':('us-east5-b',1,8)}" in c and "SPLIT={'v6e-64':16,'v6e-32':8}" in c
    assert "UNVALIDATED_SPLIT={'v6e-32'}" in c and "region='us-east5'" in c and 'europe_west4' not in c
    assert 'return all(training_done(h) or (training_live(h) and training_target(h)!=name and not wants(h)) or not needs(h) for h in YIELD_TO)' in c and 'COORD.taken_elsewhere(E)' in c
    assert 'COORD.allocation_lock()' in c and "COORD.write_combined(QUESTIONS,P/'results'/'combined')" in c


def test_coordination():
    sys.path.insert(0, '/home/rebecca'); import base_sampling_coord as C
    assert set(C.SITES) == {EU.name, P.name}
    assert C.taken_elsewhere(P.name) >= C._completed(EU)
