"""Preserve microbatch examples while replicating inputs over tensor devices."""
import jax,numpy as np
from jax.sharding import NamedSharding,PartitionSpec

def form_global_array(path,array,global_mesh):
 del path
 if global_mesh.shape.get('tensor')!=2:raise ValueError('This adapter requires tensor parallelism2')
 axes=tuple(a for a in global_mesh.axis_names if a!='tensor')
 sharding=NamedSharding(global_mesh,PartitionSpec(axes))
 shape=(jax.process_count()*array.shape[0],)+array.shape[1:]
 indices=sharding.addressable_devices_indices_map(shape)
 keys={tuple((s.start,s.stop,s.step) for s in ix) for ix in indices.values()}
 if len(indices)!=2*len(keys):raise ValueError('Tensor input replicas must be local to each worker')
 rows=sum((key[0][1] or shape[0])-(key[0][0] or 0) for key in keys)
 if rows!=array.shape[0]:raise ValueError('Local unique batch does not match input examples')
 return jax.make_array_from_process_local_data(sharding,np.asarray(array),global_shape=shape)

def install():
 from maxtext.input_pipeline import multihost_dataloading
 multihost_dataloading._form_global_array=form_global_array
