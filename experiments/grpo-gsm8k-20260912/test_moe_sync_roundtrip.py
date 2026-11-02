import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
import gemma_safe_transfer as g


def test_ep_moe_padding_fusion_roundtrip_two_versions():
    mesh=Mesh(np.asarray(jax.devices())[::-1].reshape(4,2),('expert','model'))
    # Include the real inference marker axis so consumer packing is EP-global.
    mesh=Mesh(mesh.devices.reshape(1,4,2),('attn_dp_expert','expert','model'))
    wi=jax.device_put(np.zeros((8,3,2048),np.float32),NamedSharding(mesh,P('expert',None,'model')))
    wo=jax.device_put(np.zeros((8,1024,3),np.float32),NamedSharding(mesh,P('expert','model',None)))
    rng=np.random.default_rng(5)
    for version in (0,1):
        gate=jnp.asarray(rng.normal(size=(8,3,704)).astype(np.float32)/8+version*.01)
        up=jnp.asarray(rng.normal(size=(8,3,704)).astype(np.float32)/8)
        down=jnp.asarray(rng.normal(size=(8,704,3)).astype(np.float32)/8)
        fused=np.asarray(g.transform([gate,up],wi,'moe_fuse',2))
        padded=np.asarray(g.transform([down],wo,'moe_pad',1))
        np.testing.assert_array_equal(fused[:,:,:704],np.asarray(gate))
        np.testing.assert_array_equal(fused[:,:,1024:1728],np.asarray(up))
        assert not fused[:,:,704:1024].any() and not fused[:,:,1728:].any()
        np.testing.assert_array_equal(padded[:,:704],np.asarray(down))
        assert not padded[:,704:].any()
        x=jnp.ones((8,2,3),jnp.float32)*.3
        a,b=np.split(fused,2,axis=-1)
        want=(jax.nn.gelu(x@gate)*(x@up))@down
        got=(jax.nn.gelu(x@a)*(x@b))@padded
        np.testing.assert_allclose(got,want,rtol=2e-5,atol=2e-5)
