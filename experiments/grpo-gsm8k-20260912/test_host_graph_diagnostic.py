import dataclasses
from flax import nnx
import host_offload

@dataclasses.dataclass
class Config:
    name:str='unhashable'
    values:list=dataclasses.field(default_factory=lambda:[1,2])


def test_unhashable_config_graph_can_be_logged():
    model=nnx.Dict(config=Config())
    first=host_offload.graph_fingerprint(model)
    assert len(first)==64 and first==host_offload.graph_fingerprint(model)
    model.config.values.append(3)
    assert host_offload.graph_fingerprint(model)!=first


def test_diagnostic_failure_cannot_abort_training(monkeypatch):
    def fail(_):raise ValueError('diagnostic failure')
    monkeypatch.setattr(host_offload.nnx,'graphdef',fail)
    assert host_offload.graph_fingerprint(None)=='unavailable:ValueError'
