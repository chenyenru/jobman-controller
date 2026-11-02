"""Regression for the r5 pre-generation failure using pinned upstream methods."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).parent
UPSTREAM=Path('/home/rebecca/maxtext-pinned-cc79eb8/src/maxtext/configs/pyconfig.py')

class LegacyConfigTest(unittest.TestCase):
    def test_runtime_audit_reads_actual_legacy_api_without_mutating_it(self):
        tree=ast.parse(UPSTREAM.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='HyperParameters')
        cls.decorator_list=[]
        ns={}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),cls],type_ignores=[])),str(UPSTREAM),'exec'),ns)
        config=ns['HyperParameters'].__new__(ns['HyperParameters'])
        values={'model_name':'gemma4-26b','enable_dp_attention':True,'prefuse_moe_weights':True,'fuse_expert_scales':False}
        object.__setattr__(config,'_flat_config',values)
        with self.assertRaises(AttributeError):config.model_dump()
        source=ast.parse((ROOT/'gemma_v6e32_train_entry.py').read_text())
        expr=next(n.value for n in ast.walk(source) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='effective' for t in n.targets))
        result=eval(compile(ast.Expression(expr),'runtime audit','eval'),{'runner':SimpleNamespace(model=SimpleNamespace(maxtext_config=config))})
        self.assertEqual(result,values)
        self.assertIsNot(result,values)
        result['model_name']='changed'
        self.assertEqual(config.model_name,'gemma4-26b')

if __name__=='__main__':unittest.main()
