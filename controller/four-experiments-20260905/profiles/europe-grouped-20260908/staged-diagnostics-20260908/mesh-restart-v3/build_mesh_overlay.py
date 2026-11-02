"""STAGED ONLY: create-once mesh fix over an exact pinned Geo3K source.

No imports of training/JAX, network, cloud operations, or production mutation.
Supports the exact base model or the existing, independently guarded KV overlay.
The caller must choose an unused LOCAL destination and review its manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

BASE_MODEL_SHA = '8c533b421de868d47afa20c4cd44c4a6716ec59b019ddb25c64d37c74def94cd'
KV_MODEL_SHA = 'dbbaf695502a6f3f0bdbe79fe93d223413d33da3aeff4805086fd70794cf1f33'
SAMPLER_SHA = '5aea22a0a35d36d63ffc9ec441497042c68289d423cdb3dcb1e6b2925ce061ba'

OLD_SHARD = '''def shard(x: jnp.ndarray, s: Tuple[str, ...]):
  mesh = pxla.thread_resources.env.physical_mesh
  if mesh.empty or jax.devices()[0].platform == 'cpu':
    return x
  return jax.lax.with_sharding_constraint(
      x, shd.NamedSharding(mesh, shd.PartitionSpec(*s))
  )
'''
NEW_SHARD = '''def shard(x: jnp.ndarray, s: Tuple[str, ...]):
  # Keep the existing CPU diagnostic behavior. TPU constraints must follow
  # the mesh API that is actually active at trace time.
  legacy_mesh = pxla.thread_resources.env.physical_mesh
  modern_mesh = shd.get_abstract_mesh()
  if ((legacy_mesh.empty and modern_mesh.empty)
      or jax.devices()[0].platform == 'cpu'):
    return x
  if not legacy_mesh.empty:
    # The actor uses legacy `with mesh:`. Never let an inherited modern
    # rollout context silently change its layout or device assignment.
    if not modern_mesh.empty and modern_mesh != legacy_mesh.abstract_mesh:
      raise ValueError('Conflicting modern and legacy Qwen3-VL meshes')
    return jax.lax.with_sharding_constraint(
        x, shd.NamedSharding(legacy_mesh, shd.PartitionSpec(*s))
    )
  if not modern_mesh.empty:
    # get_abstract_mesh is trace-safe; get_mesh is not callable inside jit.
    return jax.lax.with_sharding_constraint(x, shd.PartitionSpec(*s))
  return x
'''
DECODE_ANCHOR = '  def _prefill(\n'
DECODE_WRAPPER = '''  def _run_compiled_decode_fn(self, *args):
    """Trace and execute decode under this sampler's rollout mesh."""
    mesh_context = (
        jax.set_mesh(self._prefill_mesh)
        if self._prefill_mesh is not None
        else contextlib.nullcontext()
    )
    with mesh_context:
      return self._compiled_decode_fn(*args)

'''
OLD_DECODE_CALL = '''      state = self._compiled_decode_fn(
          self._flattened_model_state, state, eos_ids
      )'''
NEW_DECODE_CALL = '''      state = self._run_compiled_decode_fn(
          self._flattened_model_state, state, eos_ids
      )'''


def digest(data):
    return hashlib.sha256(data).hexdigest()


def exact_read(path, allowed):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Missing or symlinked pinned input')
    data = path.read_bytes()
    if digest(data) not in allowed:
        raise ValueError('Unrecognized input SHA256: ' + path.name)
    return data


def render(base_source, model_input=None):
    base_source = Path(base_source).absolute()
    base = exact_read(base_source / 'qwen3vl/model.py', {BASE_MODEL_SHA})
    sampler_bytes = exact_read(base_source / 'qwen3vl/sampler.py', {SAMPLER_SHA})
    model_bytes = base if model_input is None else exact_read(model_input, {BASE_MODEL_SHA, KV_MODEL_SHA})
    model = model_bytes.decode()
    sampler = sampler_bytes.decode()
    if model.count(OLD_SHARD) != 1 or sampler.count(DECODE_ANCHOR) != 1 or sampler.count(OLD_DECODE_CALL) != 1:
        raise ValueError('Exact patch anchors do not match')
    model = model.replace(OLD_SHARD, NEW_SHARD)
    sampler = sampler.replace(DECODE_ANCHOR, DECODE_WRAPPER + DECODE_ANCHOR)
    sampler = sampler.replace(OLD_DECODE_CALL, NEW_DECODE_CALL)
    files = {
        'qwen3vl/model.py': model.encode(),
        'qwen3vl/sampler.py': sampler.encode(),
        'qwen3vl/__init__.py': ('__path__.append(' + repr(str(base_source / 'qwen3vl'))
                              + ')\nfrom qwen3vl import model, params\n').encode(),
    }
    for name, content in files.items():
        compile(content, name, 'exec')
    manifest = dict(schema=1, purpose='staged mesh-context fix; no partition-rule changes',
        base_source=str(base_source), base_model_sha256=BASE_MODEL_SHA,
        sampler_input_sha256=SAMPLER_SHA, model_input_sha256=digest(model_bytes),
        output_sha256={name: digest(content) for name, content in files.items()},
        cpu_behavior='unchanged no-op', legacy_behavior='authoritative; conflicting modern context refused')
    files['mesh-overlay-manifest.json'] = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    return files, manifest


def build(base_source, destination, model_input=None):
    files, manifest = render(base_source, model_input)
    destination = Path(destination).absolute()
    if destination.exists():
        # Exact repeat is a read-only no-op. Never replace a conflicting tree.
        if destination.is_symlink() or any((destination / name).is_symlink()
                or not (destination / name).is_file()
                or (destination / name).read_bytes() != content for name, content in files.items()):
            raise ValueError('Existing overlay differs; immutable destination refused')
        return manifest
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.geo3k-mesh-stage-', dir=destination.parent))
    try:
        for name, content in files.items():
            output = staging / name
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open('xb') as handle:
                handle.write(content)
        # A unique directory claim prevents overwriting an existing output.
        destination.mkdir()
        try:
            for name in files:
                output = destination / name
                output.parent.mkdir(parents=True, exist_ok=True)
                os.link(staging / name, output)
        except BaseException:
            # Keep a partial destination for explicit review; never replace it.
            raise
    finally:
        shutil.rmtree(staging)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-source', type=Path, required=True)
    parser.add_argument('--model-input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.base_source, args.output, args.model_input), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
