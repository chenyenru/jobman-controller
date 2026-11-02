import importlib.util,sys,unittest
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp,optax
from flax import nnx
ROOT=Path(__file__).resolve().parent
for name,file in [('eq',ROOT/'check_equivalence_cpu.py'),('probe',ROOT/'completion_microbatch_probe.py')]:
 spec=importlib.util.spec_from_file_location(name,file); m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
eq=sys.modules['eq']; probe=sys.modules['probe']

class ProbeTest(unittest.TestCase):
 def test_production_accumulator_pair_and_state_preservation(self):
  model=eq.TinyActor(); optimizer=nnx.Optimizer(model,optax.adamw(1e-6),wrt=nnx.Param)
  before=(probe.state_digest(model),probe.state_digest(optimizer))
  b=eq.fixture(2)
  def micro(lo,hi,scale):
   return dict(advantages=b['advantages'][lo:hi],loss_scale=jnp.float32(scale),old_logps=jnp.full((hi-lo,11),-3.),ref_logps=jnp.full((hi-lo,11),-2.9),inputs={k:jnp.asarray(v[lo:hi]) if v is not None else None for k,v in b.items()})
  baseline=[micro(0,1,1/640),micro(1,2,1/640)]; candidate=[micro(0,2,2/640)]
  static=dict(clip_eps_low=.2,clip_eps_high=.28,clip_ratio_c=3.,kl_coeff=.01,loss_agg_mode='sequence-mean-token-mean',log_metrics=True)
  merge=lambda previous,new,scale: {'policy_loss':new['policy_loss']*scale+(previous['policy_loss'] if previous else 0)}
  def arm(items): return probe.arm(eq.training.completion_grad_accumulate_step,model,items,lambda m:m['inputs'],static,merge,optax.global_norm,True)
  a,ga=arm(baseline); b,gb=arm(candidate); c,gc=arm(baseline)
  self.assertLess(probe.differences(ga,gb)['relative_l2'],2e-5)
  self.assertTrue(probe.differences(ga,gc)['bitwise_equal'])
  self.assertAlmostEqual(a['loss'],b['loss'],places=8)
  self.assertEqual(before,(probe.state_digest(model),probe.state_digest(optimizer)))
  self.assertTrue(all(isinstance(x,np.ndarray) for x in ga))
 def test_gradient_nonfinite_rejected(self):
  with self.assertRaises(ValueError):probe.differences([np.array([1.],np.float32)],[np.array([np.nan],np.float32)])
 def test_gradient_structure_rejected(self):
  with self.assertRaises(ValueError):probe.differences([np.ones(2,np.float32)],[np.ones(3,np.float32)])
 def test_gradient_dtype_rejected(self):
  with self.assertRaises(ValueError):probe.differences([np.ones(2,np.float32)],[np.ones(2,np.float64)])
 def test_zero_gradient_difference(self):
  r=probe.differences([np.zeros(2,np.float32)],[np.zeros(2,np.float32)])
  self.assertEqual(r,dict(relative_l2=0.,max_abs=0.,bitwise_equal=True))

if __name__=='__main__':unittest.main()
