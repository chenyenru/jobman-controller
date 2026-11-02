import ast
from pathlib import Path
from types import SimpleNamespace
import pytest


def test_runtime_path_activates_real_engine_olmo3_compatibility():
    root=Path(__file__).parent
    runner=ast.parse((root/'olmo'/'run_checkpoint.py').read_text())
    assignment=next(n for n in runner.body if isinstance(n,ast.Assign)
                    and any(isinstance(t,ast.Name) and t.id=='runtime_model' for t in n.targets))
    runtime_path=eval(compile(ast.Expression(assignment.value),'<runtime-path>','eval'),
                      {'ROOT':Path('/local/olmo/step-20')})
    engine=ast.parse(Path('/home/rebecca/repo/AfterPretraining/eval/engine.py').read_text())
    predicate=next(n for n in engine.body if isinstance(n,ast.FunctionDef) and n.name=='_is_olmo3_model')
    ns={}
    exec(compile(ast.Module(body=[predicate],type_ignores=[]),'<engine-family-check>','exec'),ns)
    assert ns['_is_olmo3_model'](str(runtime_path))
    assert not ns['_is_olmo3_model']('/local/olmo/step-20/runtime-model')

@pytest.mark.parametrize('chips',[4,8])
def test_local_native_snapshot_and_protocol_are_preserved(chips):
    source=Path(__file__).parent/'olmo'/'run_checkpoint.py'
    tree=ast.parse(source.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='checkpoint_config')
    original={'generation_seed':0,'tasks':['aime:2022-2025::tailsft'],
              'generation_shard_count':1,'model':'hub-id','model_revision':'f'*40}
    ns={'_original_config':lambda args:dict(original),
        'runtime_model':Path('/local/pinned/olmo3-runtime-model'), 'ROOT':Path('/local/work'),
        'os':SimpleNamespace(environ={'EXPECTED_LOCAL_CHIPS':str(chips)}),'STEP':20}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),ns)
    result=ns['checkpoint_config'](SimpleNamespace(seed=0,mode='finalize'))
    assert result['model']=='/local/pinned/olmo3-runtime-model'
    assert 'outputs-corrected' in result['local_output_dir']
    assert 'checkpoints-corrected' in result['prediction_checkpoint_dir']
    assert result['model_revision']==original['model_revision']
    assert result['generation_seed']==0 and result['tasks']==original['tasks']
    assert result['generation_shard_count']==1
    assert result['axis_dims']==[chips,1,1,1,1]
    assert result['prediction_checkpoint_interval']==8


def topology_validator():
    source=Path(__file__).parent/'olmo'/'run_checkpoint.py'
    tree=ast.parse(source.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='topology_is_safe')
    ns={}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),ns)
    return ns['topology_is_safe']


def topology(*, processes, devices, local, initialized=False, platform='tpu', index=0):
    counts={str(i):local for i in range(processes)} if devices==processes*local else {'0':devices}
    return dict(distributed_initialized=initialized,process_count=processes,process_index=index,
        device_count=devices,local_device_count=local,platforms=[platform],
        process_device_counts=counts,local_process_indices=[index])


def test_v6e32_accepts_pjrt_discovered_eight_process_collective():
    validate=topology_validator()
    observed=topology(processes=8,devices=32,local=4,index=5)
    assert observed['distributed_initialized'] is False
    assert validate(observed,8,32,4)


@pytest.mark.parametrize('change',[
    {'process_count':1,'process_index':0,'process_device_counts':{'0':4}},
    {'device_count':4,'process_device_counts':{'0':4}},
    {'local_device_count':8},
    {'platforms':['cpu']},
    {'process_device_counts':{'0':4,'1':4,'2':4,'3':4,'4':4,'5':4,'6':4,'7':3,'8':1}},
    {'local_process_indices':[0,1]},
])
def test_v6e32_rejects_partial_or_unsafe_collectives(change):
    observed=topology(processes=8,devices=32,local=4)
    observed.update(change)
    assert not topology_validator()(observed,8,32,4)


def test_single_host_requires_non_distributed_exact_local_topology():
    validate=topology_validator()
    assert validate(topology(processes=1,devices=8,local=8),1,8,8)
    assert not validate(topology(processes=1,devices=8,local=8,initialized=True),1,8,8)
