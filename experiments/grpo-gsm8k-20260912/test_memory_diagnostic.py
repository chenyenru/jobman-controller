"""Run on eight CPU devices; no model checkpoint or TPU access required."""
import unittest
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
import memory_diagnostic as md


class MemoryDiagnosticTest(unittest.TestCase):
    def setUp(self):
        mesh = jax.sharding.Mesh(np.array(jax.devices()).reshape(4, 2), ('fsdp', 'tp'))
        self.sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('fsdp', 'tp'))
        self.value = jax.device_put(jnp.ones((16, 8), dtype=jnp.bfloat16), self.sharding)

    def test_aliases_follow_replacement(self):
        model = nnx.Dict(weight=nnx.Param(self.value))
        alias = model
        state = nnx.state(model)
        state = jax.tree.map(lambda x: x * 2, state)
        result = md.replace_model_state(model, state)
        self.assertIs(result, alias)
        np.testing.assert_array_equal(np.asarray(alias.weight[...]), np.full((16, 8), 2))

    def test_nnx_adam_init_and_update_match(self):
        model = nnx.Dict(weight=nnx.Param(self.value))
        params = nnx.state(model, nnx.Param)
        def factory(learning_rate):
            return optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate))
        tx = optax.inject_hyperparams(factory)(learning_rate=1e-4)
        wrapped = md.sharded_optimizer(tx)
        actual = wrapped.init(params)
        expected = tx.init(params)
        moments = [x for x in jax.tree.leaves(actual) if x.shape == (16, 8)]
        self.assertEqual(len(moments), 2)
        for moment in moments:
            self.assertEqual(moment.sharding, self.sharding)
            self.assertEqual(moment.dtype, jnp.bfloat16)
        grads = jax.tree.map(jnp.ones_like, params)
        got = wrapped.update(grads, actual, params)
        want = tx.update(grads, expected, params)
        for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want)):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-6)
        nnx.Optimizer(model, wrapped, wrt=nnx.Param)


if __name__ == '__main__':
    unittest.main()
