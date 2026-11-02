"""Registration preflight for the SFT80-RLVR step-153 GSM8K/MATH-500 eval controller."""
import json,py_compile,re,subprocess,sys
from pathlib import Path
P=Path(__file__).parent
def test_required_files():
    need=['controller.py','worker.py','remote_agent.py','east_stage.py','bootstrap_east.py','restore_hf.py','reference/gsm8k/protocol.json','reference/math500/protocol.json','sources/153.json',
          '/home/rebecca/controller/central-recovery-20260920/instance_retry.py','/home/rebecca/gemma4-cot6144-eval-20260919/gsm8k.json','/home/rebecca/gemma4-cot6144-eval-20260919/math500.json',
          '/home/rebecca/gemma4-cot6144-eval-20260919/evaluate.py','/home/rebecca/gsm8k-distilled-6144-20260916/sft-runtime-sources/maxtext','/home/rebecca/gsm8k-distilled-6144-20260916/runtime-build-tools/bin/uv',
          '/home/rebecca/ngu-section5-20260916/sync-grpo/replacement-staging/python-3.12.14.tar.gz','/home/rebecca/gemma4-math-transfer-20260915/scoring_worker.py',
          '/home/rebecca/grpo-gsm8k-20260912/sft80-rlvr-beta0-v5p64-20261004/completion.json']
    assert [n for n in need if not (P/n).exists()]==[]
def test_compiles_and_source():
    for f in ('controller.py','worker.py','remote_agent.py','east_stage.py','bootstrap_east.py'):py_compile.compile(str(P/f),doraise=True)
    s=json.loads((P/'sources/153.json').read_text());c=json.loads(Path('/home/rebecca/grpo-gsm8k-20260912/sft80-rlvr-beta0-v5p64-20261004/completion.json').read_text())
    assert s['region']=='us-east5' and s['checkpoint_dir'].startswith('gs://rebecca_east5/') and s['checkpoint_step']==153 and s['checkpoint_tree_prefix']=='base'
    assert c['uri']==s['checkpoint_dir']+'153' and c['metadata_sha256']==s['metadata_sha256']
def test_no_stale_paths():
    for f in ('controller.py','worker.py','remote_agent.py'):
        t=(P/f).read_text();assert '/home/rebecca/gemma4-grpo-stopturn4096' not in t and 'evaluations/gemma4-grpo-stopturn4096' not in t,f
def test_scope():
    t=(P/'controller.py').read_text()
    assert "DATASETS=['gsm8k_rl','math500_rl','gsm8k','math500']" in t and "STEPS=[153,73,233]" in t and "STEP_DATASETS={153:DATASETS,73:['gsm8k_rl','math500_rl','gsm8k','math500'],233:['gsm8k','math500']}" in t and "SHARD_RULES=[[0, 16]]" in t
    assert "'v6e-8':('us-east5-b',1,8)" in t and "'v5p-64':('us-east5-a',8,4)" in t
def test_prompts_match_reference_evals():
    w=(P/'worker.py').read_text()
    assert "RL_SYSTEM='You are given a math problem. Solve it carefully. Put your reasoning between <reasoning> and </reasoning>. Then put only the final numerical answer between <answer> and </answer>.'" in w
    assert "\\nPlease reason step by step, and put your final answer within \\\\boxed{}." in w
def test_step73_source():
    import json
    v=json.loads((P/'sources'/'73.json').read_text())
    assert v['checkpoint_step']==73 and v['region']=='us-east5' and v['checkpoint_tree_prefix']=='base'
    assert v['checkpoint_dir'].startswith('gs://rebecca_east5/') and v['checkpoint_dir'].endswith('/checkpoints/actor/')
    assert v['metadata_sha256']=='7c13ec3f8dfc19b08b59654fe72314a5a1144ed9c44d0e02acffa0d9b8fefe6b'
def test_step233_source():
    import json   # RL-Zero std-prompt eval (user 2026-10-16) from the verified us-east5 copy
    v=json.loads((P/'sources'/'233.json').read_text())
    assert v['checkpoint_step']==233 and v['region']=='us-east5' and v['checkpoint_tree_prefix']=='base'
    assert v['load_parameters_path'].startswith('gs://rebecca_east5/afterpretraining/cross-region-copies/rl0-233-') and 'crc32c identical' in v['copy']['verified']
