"""Workload-only deterministic SFT resume; no cloud or scheduler operations."""
from __future__ import annotations


def validate_resume(step, metadata, *, recipe_hash, data_hash, accumulation=4):
    if type(step) is not int or step < 0:
        raise ValueError('Invalid restored optimizer step')
    if step == 0:
        return 0
    expected = dict(recipe_hash=recipe_hash, data_hash=data_hash,
                    optimizer_steps=step, consumed_microbatches=step * accumulation)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f'Full-state recovery metadata mismatch: {key}')
    if metadata.get('checkpoint_kind') != 'full-model-and-optimizer':
        raise ValueError('Model-only checkpoint cannot resume SFT')
    return expected['consumed_microbatches']


def install_data_resume(hook_class, *, recipe_hash, data_hash, accumulation=4):
    original = hook_class.load_next_train_batch

    def load(self, ctx):
        if not getattr(self, '_cot_resume_done', False):
            step = ctx.train_steps
            count = validate_resume(step, ctx._restored_custom_metadata,
                recipe_hash=recipe_hash, data_hash=data_hash, accumulation=accumulation)
            if ctx.iter_steps != count:
                raise ValueError('Restored optimizer/data counters disagree')
            for _ in range(count):
                if original(self, ctx) is None:
                    raise RuntimeError('Dataset exhausted before restored data position')
            self._cot_resume_done = True
        return original(self, ctx)

    hook_class.load_next_train_batch = load
    return original
