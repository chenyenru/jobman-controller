"""Create a local model overlay from the exact pinned source; leave it intact."""
import hashlib
from pathlib import Path
import sys
source=Path(sys.argv[1]); destination=Path(sys.argv[2])/'qwen3vl'
base=(source/'qwen3vl/model.py').read_text()
assert hashlib.sha256(base.encode()).hexdigest()=='8c533b421de868d47afa20c4cd44c4a6716ec59b019ddb25c64d37c74def94cd'
assert base.count("      def _update_cache_row(\n          cache_row: jax.Array,\n          update_row: jax.Array,\n          row_end_index: jax.Array,\n      ) -> jax.Array:\n        return jax.lax.dynamic_update_slice(\n            cache_row,\n            update_row,\n            (row_end_index, 0, 0),\n        )\n\n      # Each row owns its cache cursor.  Using end_index[0] silently writes\n      # every row at row 0's position when callers decode ragged/chunked\n      # sequences. This is a fixed-capacity buffer, not a ring: callers must\n      # provision enough space for prefill plus every generated token.\n      value_proj = jax.vmap(_update_cache_row)(\n          cache['v'], value_proj, end_index\n      )\n      key_proj = jax.vmap(_update_cache_row)(\n          cache['k'], key_proj, end_index\n      )\n")==1
model=base.replace("      def _update_cache_row(\n          cache_row: jax.Array,\n          update_row: jax.Array,\n          row_end_index: jax.Array,\n      ) -> jax.Array:\n        return jax.lax.dynamic_update_slice(\n            cache_row,\n            update_row,\n            (row_end_index, 0, 0),\n        )\n\n      # Each row owns its cache cursor.  Using end_index[0] silently writes\n      # every row at row 0's position when callers decode ragged/chunked\n      # sequences. This is a fixed-capacity buffer, not a ring: callers must\n      # provision enough space for prefill plus every generated token.\n      value_proj = jax.vmap(_update_cache_row)(\n          cache['v'], value_proj, end_index\n      )\n      key_proj = jax.vmap(_update_cache_row)(\n          cache['k'], key_proj, end_index\n      )\n","      value_proj = update_kv_cache(cache['v'], value_proj, end_index)\n      key_proj = update_kv_cache(cache['k'], key_proj, end_index)\n").replace('import dataclasses','from kv_update import update_kv_cache\nimport dataclasses',1)
destination.mkdir(parents=True,exist_ok=True)
(destination/'model.py').write_text(model)
(destination/'__init__.py').write_text('__path__.append('+repr(str(source/'qwen3vl'))+')\nfrom qwen3vl import model, params\n')
print('GEO3K_KV_OVERLAY_SHA256='+hashlib.sha256(model.encode()).hexdigest(),flush=True)
