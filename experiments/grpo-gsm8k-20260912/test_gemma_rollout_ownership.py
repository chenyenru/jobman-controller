import ast
import contextlib
from pathlib import Path
import types
from unittest.mock import Mock
import numpy as np
import pytest
import gemma_rollout_ownership as g


def test_actual_pinned_old_logps_never_syncs_empty_external_state(tmp_path):
    source=Path(__file__).parent/'transfer-eval-audit-20260916/tunix__rl__rl_cluster.py'
    tree=ast.parse(source.read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='RLEngine')
    wanted={'get_old_per_token_logps','_maybe_load_model_from_cpu','_maybe_offload_model_to_cpu'}
    nodes=[x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in wanted]
    path=tmp_path/'pinned.py';path.write_text('from __future__ import annotations\n'+ast.unparse(ast.Module(body=nodes,type_ignores=[])))
    role=types.SimpleNamespace(name='ROLLOUT');nnx=types.SimpleNamespace(state=Mock(side_effect=AssertionError('No NNX model exists')))
    scope={'nnx':nnx,'jnp':np,'gc':types.SimpleNamespace(collect=Mock()),'Role':types.SimpleNamespace(ROLLOUT=role),
           'rl_utils':types.SimpleNamespace(chunk_slices_by_size=lambda stop,step:[slice(0,stop)])}
    exec(compile(path.read_text(),str(path),'exec'),scope)
    patched,proof=g.guard_updates(scope['get_old_per_token_logps'])
    engine=types.SimpleNamespace(cluster_config=types.SimpleNamespace(offload_to_cpu=True),_get_mesh_and_logical_axis_rules_cm=lambda role:contextlib.nullcontext(),
       rollout=types.SimpleNamespace(model=lambda:None,update_params=Mock(),get_per_token_logps=lambda p,c:np.ones_like(c)))
    for name in ['_maybe_load_model_from_cpu','_maybe_offload_model_to_cpu']:
        setattr(engine,name,types.MethodType(g.skip_external_model(scope[name]),engine))
    got=patched(engine,np.ones((16,2)),np.ones((16,3)))
    assert got.shape==(16,3);engine.rollout.update_params.assert_not_called();nnx.state.assert_not_called()
    assert proof['original_sha256']!=proof['patched_sha256']


def test_nnx_models_keep_offload_policy_and_unknown_none_fails():
    fn=Mock();wrapped=g.skip_external_model(fn);model=object();role=types.SimpleNamespace(name='ACTOR')
    wrapped('engine',model,role);fn.assert_called_once_with('engine',model,role)
    with pytest.raises(ValueError):wrapped('engine',None,role)
