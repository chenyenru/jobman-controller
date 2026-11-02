def jit_train_and_eval_step(
    self, skip_jit: bool = False, cache_nnx_graph: bool = False
):
  """Creates and returns the train and eval step functions.

  This function will return the cached ones if available.

  Args:
    skip_jit: If True, the train and eval step functions will not be JITed.
    cache_nnx_graph: If True, the nnx graph will be cached.

  Returns:
    A tuple of train and eval step functions.
  """
  train_step = self.create_train_step_fn()
  eval_step = self.create_eval_step_fn()
  if skip_jit:
    return train_step, eval_step

  if self._jitted_train_step_fn is None:
    self._shard_optimizer(pxla.thread_resources.env.physical_mesh)
    self._jitted_train_step_fn = nnx.jit(
        train_step, donate_argnames=("optimizer", "grad_accumulator")
    )
    self._jitted_eval_step_fn = nnx.jit(eval_step)

    def maybe_cache_and_partial(f, *args):
      if cache_nnx_graph:
        # wrap with partial so we can access jitted_fn in a consistent way.
        return functools.partial(nnx.cached_partial(f, *args))
      else:
        return functools.partial(f, *args)

    self._jitted_train_step_fn = maybe_cache_and_partial(
        self._jitted_train_step_fn,
        self.model,
        self.optimizer,
        self.grad_accumulator,
    )
    self._jitted_eval_step_fn = maybe_cache_and_partial(
        self._jitted_eval_step_fn, self.model
    )
  return self._jitted_train_step_fn, self._jitted_eval_step_fn
