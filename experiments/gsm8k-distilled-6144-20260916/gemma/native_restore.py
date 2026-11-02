"""Full-state restore gate for the verified Tunix checkpoint API generations."""


def install(manager_class, expected_step):
    original = manager_class.maybe_restore

    def strict_restore(self, model, optimizer=None, step=None, **kwargs):
        if hasattr(self, '_checkpointer'):
            manager = self._checkpointer
            chosen = step if step is not None else self.latest_step()
            metadata = (manager.checkpointables_metadata(chosen).metadata
                        if manager is not None and chosen is not None else {})
        elif hasattr(self, '_checkpoint_manager'):
            manager = self._checkpoint_manager
            chosen = step if step is not None else (manager.latest_step() if manager is not None else None)
            metadata = manager.metadata(chosen).item_metadata if manager is not None and chosen is not None else {}
        else:
            raise RuntimeError('Unsupported Tunix checkpoint API')
        if (chosen or 0) != expected_step:
            raise RuntimeError('Checkpoint step differs from authorized smoke restore step')
        if chosen is not None and (optimizer is None or kwargs.get('restore_only_lora_params', False)
                                   or not {'model_params', 'optimizer_state'} <= set(metadata)):
            raise RuntimeError('Refusing incomplete or partial SFT restore')
        return original(self, model, optimizer=optimizer, step=step, **kwargs)

    manager_class.maybe_restore = strict_restore
    return original
