"""Registration preflight for the fp32 step-233 GSM8K eval controller."""
import json,py_compile,sys
from pathlib import Path
P=Path(__file__).parent
def test_required_files():
    need=['controller.py','worker.py','remote_agent.py','east_stage.py','bootstrap_east.py','restore_hf.py','reference/gsm8k/protocol.json','sources/233.json',
          '/home/rebecca/controller/central-recovery-20260920/instance_retry.py','/home/rebecca/gemma4-cot6144-eval-20260919/gsm8k.json',
          '/home/rebecca/gsm8k-distilled-6144-20260916/sft-runtime-sources/maxtext','/home/rebecca/gsm8k-distilled-6144-20260916/runtime-build-tools/bin/uv',
          '/home/rebecca/ngu-section5-20260916/sync-grpo/replacement-staging/python-3.12.14.tar.gz','/home/rebecca/gemma4-math-transfer-20260915/scoring_worker.py']
    assert [n for n in need if not (P/n).exists()]==[]
def test_compiles_and_source():
    for f in ('controller.py','worker.py','remote_agent.py','east_stage.py','bootstrap_east.py'):py_compile.compile(str(P/f),doraise=True)
    s=json.loads((P/'sources/233.json').read_text());assert s['region']=='us-central1' and s['checkpoint_dir'].startswith('gs://rebecca_central1/') and s['checkpoint_step']==233
def test_scope():
    t=(P/'controller.py').read_text()
    assert "prompt_variant='rl_training_system_prompt'" in t and "SHARD_RULES=[[0, 1], [13, 32]]" in t and "DATASETS=['gsm8k']" in t and "STEPS=[233]" in t and "TPU='zhuangl-v5p-64'" in t and 'per_device_batch_size=1.0,shard_size=32,shard_rules=SHARD_RULES' in t
