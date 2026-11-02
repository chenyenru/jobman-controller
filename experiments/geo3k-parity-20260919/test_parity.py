import importlib.util,json
from pathlib import Path
R=Path(__file__).resolve().parent

def test_distributed_minibatches_match_verl():
    order=json.loads((R/'train-order.json').read_text())
    for batch in range(20):
        chunks=[]
        for update in range(4):
            chunks.append([order[batch*512+update*128+h*16+i] for h in range(8) for i in range(16)])
        assert sum(chunks,[])==order[batch*512:(batch+1)*512]

def test_eval_padding_does_not_duplicate_examples():
    ids=[h*76+i for h in range(8) for i in range(76) if h*76+i<601]
    assert ids==list(range(601))

def test_shared_reward_matches_tpu():
    from qwen3vl.reward_fn.geo3k import score
    spec=importlib.util.spec_from_file_location('vr',R/'verl_reward.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    outputs=['<think>test</think> \\boxed{2}','\\boxed{2}','<think>x</think> \\boxed{3}','no answer']
    answers,formats=score(outputs,[['2']]*len(outputs))
    for text,a,f in zip(outputs,answers,formats):
        result=m.compute_score('hiyouga/geometry3k',text,'2')
        assert result['score']==.9*a+.1*f
        assert result['acc']==a
