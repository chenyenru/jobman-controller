import dataclasses
import json
from types import SimpleNamespace
import numpy as np
import pytest
import gemma_update_capture as g

@dataclasses.dataclass
class Example:
    tokens: object
    advantages: object
    old_logps: object=None
    segments: int=2


def test_roundtrip_and_complete_gate(tmp_path):
    identity={'checkpoint':'same-step-zero','required_microbatches':32}
    ex=Example(np.arange(8,dtype=np.int32),np.arange(8,dtype=np.float32))
    g.save_chunk(tmp_path,[ex]*16,identity)
    with pytest.raises(ValueError,match='Incomplete'):g.load_complete(tmp_path,identity,Example)
    g.save_chunk(tmp_path,[ex]*16,identity)
    got=g.load_complete(tmp_path,identity,Example)
    assert len(got)==32 and got[0].old_logps is None and got[0].segments==2
    np.testing.assert_array_equal(got[-1].tokens,ex.tokens)
    assert got[-1].advantages.dtype==ex.advantages.dtype
    with pytest.raises(ValueError,match='mismatch'):
        g.load_complete(tmp_path,{**identity,'checkpoint':'wrong'},Example)
    p=tmp_path/'chunk-0000.npz';p.write_bytes(p.read_bytes()+b'corruption')
    with pytest.raises(ValueError,match='checksum'):g.load_complete(tmp_path,identity,Example)


def test_bfloat16_roundtrip(tmp_path):
    import ml_dtypes
    identity={'required_microbatches':1}
    ex=Example(np.array([1,2],dtype=ml_dtypes.bfloat16),np.zeros(2))
    g.save_chunk(tmp_path,[ex],identity)
    got=g.load_complete(tmp_path,identity,Example)[0]
    assert got.tokens.dtype==ex.tokens.dtype
    np.testing.assert_array_equal(got.tokens,ex.tokens)


def test_capture_precedes_consumer_and_preserves_return(tmp_path,monkeypatch):
    examples=[Example(np.arange(2),np.ones(2))]
    class Learner:
        def _process_accumulated_batches(self,**kwargs):return examples
    monkeypatch.setattr(g,'context',lambda _: {'required_microbatches':1})
    g.install(Learner,tmp_path)
    learner=Learner();learner.rl_engine=SimpleNamespace(actor_trainer=SimpleNamespace(optimizer=SimpleNamespace(step=np.array(0))))
    got=learner._process_accumulated_batches(mode=SimpleNamespace(name='TRAIN'))
    assert got is examples
    assert (tmp_path/'update-inputs/chunk-0000.json').exists()
