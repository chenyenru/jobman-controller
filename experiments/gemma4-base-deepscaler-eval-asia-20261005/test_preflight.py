"""Registration preflight for the Gemma 4 base DeepScaleR eval controller (asia-northeast1-b)."""
import json,py_compile,hashlib,subprocess
from pathlib import Path
P=Path(__file__).parent
H=Path('/home/rebecca')
def test_required_files():
    need=['controller.py','worker.py','remote_agent.py','stage_asia.py','bootstrap_asia.py','convert.sh','score.py','wandb_log.py','manifest.json','checkpoint-source.json','checkpoint-source-europe-west4.json','chat_template.jinja','tokenizer/tokenizer.json','tokenizer/tokenizer_config.json','data/source.json','score-venv/bin/python',
          *[f'data/{k}.json' for k in ['aime','amc','math','minerva','olympiad_bench']],
          '/home/rebecca/controller/central-recovery-20260920/instance_retry.py','/home/rebecca/gsm8k-distilled-6144-20260916/sft-runtime-sources/maxtext/src/maxtext/checkpoint_conversion/to_maxtext.py',
          '/home/rebecca/gemma4-cot6144-eval-20260919/cache-fix/attentions.py','/home/rebecca/gemma4-cot6144-eval-20260919/cache-fix/attention_op.py','/home/rebecca/gsm8k-distilled-6144-20260916/gemma/europe-v6e16-production/tracked_entry.py',
          '/home/rebecca/gsm8k-distilled-6144-20260916/gemma/install_interpreter.py','/home/rebecca/gsm8k-distilled-6144-20260916/gemma/europe-v6e16-production/runtime-setup/bootstrap_runtime.py','/home/rebecca/gsm8k-distilled-6144-20260916/gemma/runtime-installed-provenance.json',
          '/home/rebecca/gsm8k-distilled-6144-20260916/gemma/runtime-source-review/prepared/sharding_utils.py','/home/rebecca/gemma4-sft80-rlvr-step153-eval-20261004/reference/gsm8k/protocol.json',
          '/home/rebecca/gsm8k-distilled-6144-20260916/runtime-build-tools/bin/uv','/home/rebecca/ngu-section5-20260916/sync-grpo/replacement-staging/python-3.12.14.tar.gz','/home/rebecca/math-transfer-20260915/tools-venv/bin/python']
    assert [n for n in need if not (P/n).exists()]==[]
def test_compiles():
    for f in ('controller.py','worker.py','remote_agent.py','stage_asia.py','bootstrap_asia.py','score.py','wandb_log.py'):py_compile.compile(str(P/f),doraise=True)
def test_data_hashes():
    s=json.loads((P/'data/source.json').read_text())
    for k,v in s.items():
        assert hashlib.sha256((P/'data'/(k+'.json')).read_bytes()).hexdigest()==v['normalized_sha256'] and len(json.loads((P/'data'/(k+'.json')).read_text()))==v['rows']
    assert {k:v['rows'] for k,v in s.items()}=={'aime':30,'amc':83,'math':500,'minerva':272,'olympiad_bench':675}
def test_scope_is_asia_only():
    for f in ('controller.py','worker.py','remote_agent.py','stage_asia.py','bootstrap_asia.py','convert.sh'):
        t=(P/f).read_text();assert 'rebecca_east5' not in t and 'rebecca_central1' not in t,f
    t=(P/'controller.py').read_text();assert "ZONE='asia-northeast1-b'" in t and "'v6e-8':('europe-west4-a',1,8)" in t
def test_protocol_constants():
    w=(P/'worker.py').read_text()
    assert "NEW=6144;PREFILL=2048" in w and "SAMPLES=16;TEMPERATURE=0.6;TOP_P=0.95;SEED=0" in w
    assert "INSTRUCTION=\"Let's think step by step and output the final answer within \\\\boxed{}.\"" in w
    m=json.loads((P/'manifest.json').read_text());h=m.pop('manifest_sha256')
    assert hashlib.sha256(json.dumps(m,sort_keys=True,separators=(',',':')).encode()).hexdigest()==h
def test_grader_accepts_gold():
    rows=json.loads((P/'data/aime.json').read_text())[:5]
    inp=''.join(json.dumps(dict(id=r['index'],text='\\boxed{'+str(r['answer'])+'}',answer=r['answer']))+'\n' for r in rows)
    out=[json.loads(l) for l in subprocess.run([str(P/'score-venv/bin/python'),str(P/'score.py')],input=inp,capture_output=True,text=True,check=True).stdout.splitlines()]
    assert all(o['correct'] for o in out) and len(out)==5
