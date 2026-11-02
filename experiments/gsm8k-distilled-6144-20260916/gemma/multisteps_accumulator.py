"""SFT-only omission of unused native buffers when Optax owns accumulation."""
import ast
import hashlib
import inspect

EXPECTED_CLASS_SHA256 = '45473dcfbef95a54cc8e7c242cce5cd2f69480b2fceb19f5df4e8b567001965b'


def guarded_class(original):
    class ExternalAccumulator(original):
        def __init__(self, model, wrt, *, allocate_grads=True, **kwargs):
            super().__init__(model, wrt, allocate_grads=False, **kwargs)

        def add(self, *args, **kwargs):
            raise RuntimeError('SFT Optax MultiSteps owns accumulation; native accumulation is forbidden')

        get = add
        reset = add
    return ExternalAccumulator


def install(module):
    source = inspect.getsource(module)
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'GradientAccumulator')
    digest = hashlib.sha256(ast.get_source_segment(source, node).encode()).hexdigest()
    if digest != EXPECTED_CLASS_SHA256:
        raise RuntimeError('Unverified native accumulator source; refusing SFT allocation override')
    module.GradientAccumulator = guarded_class(module.GradientAccumulator)
