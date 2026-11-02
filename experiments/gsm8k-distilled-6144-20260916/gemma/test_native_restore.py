from types import SimpleNamespace
import unittest
from native_restore import install


class NativeRestoreTests(unittest.TestCase):
    def manager(self, step=1, items=('model_params', 'optimizer_state'), modern=True):
        class Manager:
            def latest_step(self): return step
            def maybe_restore(self, model, optimizer=None, step=None, **kwargs):
                return 'restored', kwargs
        obj=Manager()
        if modern:
            obj._checkpointer=SimpleNamespace(checkpointables_metadata=lambda s:SimpleNamespace(metadata=dict.fromkeys(items)))
        else:
            obj._checkpoint_manager=SimpleNamespace(latest_step=lambda:step,metadata=lambda s:SimpleNamespace(item_metadata=dict.fromkeys(items)))
        install(Manager, 1)
        return obj

    def test_full_state_both_apis(self):
        for modern in (True,False):
            self.assertEqual(self.manager(modern=modern).maybe_restore(None,object(),restore_only_lora_params=False)[0],'restored')

    def test_partial_missing_or_wrong_step(self):
        for manager,kwargs in [(self.manager(items=('model_params',)),{}),
                               (self.manager(step=2),{}),
                               (self.manager(),{'restore_only_lora_params':True})]:
            with self.assertRaises(RuntimeError):manager.maybe_restore(None,object(),**kwargs)
        with self.assertRaises(RuntimeError):self.manager().maybe_restore(None)


if __name__=='__main__':unittest.main()
