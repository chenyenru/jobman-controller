import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).parent
BRANCHES=['v6e32-east5-recovery-20260919','v5p64-east5-production-20260919']

class StrictConfig(dict):
    def update(self, values, allow_val_change=False):
        if not allow_val_change:
            for k,v in values.items():
                if k in self and self[k]!=v:
                    raise ValueError('resumed config changed')
        super().update(values)

class RecoveryMetadataTest(unittest.TestCase):
    def test_resumed_provenance_keeps_attempt_history(self):
        for branch in BRANCHES:
            tree=ast.parse((ROOT/branch/'gemma_production_entry_20260919.py').read_text())
            block=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=='wandb.run is not None')
            code=compile(ast.fix_missing_locations(ast.Module(body=[block],type_ignores=[])),'provenance','exec')
            history_key='runtime_provenance_attempts' if branch.startswith('v6e') else 'runtime_provenance_by_attempt'
            cfg=StrictConfig(runtime_provenance_hash='old', **{history_key:{'old-attempt':'old'}})
            import os
            env={'wandb':SimpleNamespace(run=SimpleNamespace(config=cfg)),'os':os,'proof':{'manifest_hash':'new'}}
            with patch.dict(os.environ,{'GRPO_RUN_ID':'new-attempt','GEMMA_STAGED_SMOKE':'0'}):
                exec(code,env)
            self.assertEqual(cfg['runtime_provenance_hash'],'new')
            self.assertEqual(cfg[history_key]['old-attempt'],'old')
            self.assertEqual(cfg[history_key]['new-attempt'],'new')

if __name__=='__main__':unittest.main()

class PlacementGuardTest(unittest.TestCase):
    def test_three_approved_zones_and_rejection(self):
        import os
        p=ROOT/BRANCHES[0]
        for filename in ['gemma_production_entry_20260919.py','gemma_production_kernel_contract.py','gemma_production_safe_transfer.py']:
            tree=ast.parse((p/filename).read_text())
            guards=[n for n in ast.walk(tree) if isinstance(n,ast.If) and 'TPU_ZONE' in ast.unparse(n.test)]
            self.assertEqual(len(guards),1)
            expr=compile(ast.Expression(guards[0].test),'placement','eval')
            for zone in ['europe-west4-a','us-central1-b','us-east5-b','us-west1-a']:
                with patch.dict(os.environ,{'GEMMA_GRPO_PRODUCTION':'1','GEMMA_GRPO_HOST_OPTIMIZER':'0','TPU_WORKER_COUNT':'8','TPU_ACCELERATOR':'v6e-32','TPU_ZONE':zone}):
                    self.assertEqual(eval(expr,{'os':os,'devices':32}),zone=='us-west1-a',filename)
