import unittest
from types import SimpleNamespace
from resume_guard import install_data_resume, validate_resume

class ResumeTests(unittest.TestCase):
    def make(self, step=2, **changes):
        md=dict(recipe_hash='r',data_hash='d',optimizer_steps=step,
                consumed_microbatches=step*4,checkpoint_kind='full-model-and-optimizer')
        md.update(changes)
        return SimpleNamespace(train_steps=step,iter_steps=step*4,_restored_custom_metadata=md)
    def hooks(self, n=20):
        class Hook:
            def __init__(self): self.rows=iter(range(n))
            def load_next_train_batch(self, ctx): return next(self.rows, None)
        install_data_resume(Hook,recipe_hash='r',data_hash='d')
        return Hook()
    def test_continuation_matches_uninterrupted_order(self):
        uninterrupted=self.hooks();fresh=self.make(0)
        full=[uninterrupted.load_next_train_batch(fresh) for _ in range(20)]
        resumed=self.hooks();ctx=self.make()
        self.assertEqual([resumed.load_next_train_batch(ctx) for _ in range(12)],full[8:])
    def test_no_double_skip(self):
        h=self.hooks();ctx=self.make();self.assertEqual(h.load_next_train_batch(ctx),8)
        ctx.train_steps=3;ctx.iter_steps=12
        self.assertEqual(h.load_next_train_batch(ctx),9)
    def test_wrong_dataset_rejected(self):
        with self.assertRaisesRegex(ValueError,'data_hash'):self.hooks().load_next_train_batch(self.make(data_hash='other'))
    def test_wrong_recipe_rejected(self):
        with self.assertRaisesRegex(ValueError,'recipe_hash'):self.hooks().load_next_train_batch(self.make(recipe_hash='other'))
    def test_model_only_rejected(self):
        with self.assertRaisesRegex(ValueError,'Model-only'):self.hooks().load_next_train_batch(self.make(checkpoint_kind='model'))
    def test_bad_counter_rejected(self):
        ctx=self.make();ctx.iter_steps=7
        with self.assertRaisesRegex(ValueError,'counters'):self.hooks().load_next_train_batch(ctx)
    def test_short_dataset_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'exhausted'):self.hooks(5).load_next_train_batch(self.make())
    def test_zero_start(self):
        self.assertEqual(self.hooks().load_next_train_batch(self.make(0)),0)

if __name__=='__main__':unittest.main()
