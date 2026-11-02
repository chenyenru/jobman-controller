# Staged KV diagnostic replay

This helper is not installed in the trainer. Invoke it synchronously at a quiescent boundary after restoring full state24/rollout6 and constructing the original eight-row sampler. It never starts training, changes an optimizer/data counter, advances a persistent RNG, or makes a promotion decision.

## Interface

```python
from kv_replay import run_replay

report = run_replay(
    sampler,
    actual_production_request,
    '/exact/local/path/kv-replay.json',
    receipt_path='/exact/local/path/fleet-restored-CURRENTTOKEN.json',
    expected_checkpoint_step=24,
    max_decode_steps=2047,
    max_seconds=600,
)
```

`actual_production_request` is one original8-row `generate_with_tokens` request: actual prompt/image rows, original effective scalar seed, temperature/top_p/top_k/EOS/forbidden-token settings, actual vision padding targets, `forced_prompt_length=1024`, `max_new_tokens=2048`, and `return_logprobs=True`. The receipt must identify the full state actually loaded into the supplied sampler; the helper validates receipt metadata but does not independently rehash model weights.

To compare the original helper with a separately loaded decode-only candidate:

```python
import qwen3vl.model as model_module
import kv_update as original_helper
from kv_replay import make_variant_context

# candidate_helper is the reviewed module loaded from its exact local file.
variant = make_variant_context(model_module, original_helper, candidate_helper)
report = run_replay(
    sampler, actual_production_request, '/exact/local/path/kv-decode-only-replay.json',
    receipt_path='/exact/local/path/fleet-restored-CURRENTTOKEN.json',
    expected_checkpoint_step=24, variant_context=variant,
)
```

The context handles the overlay's import-by-value binding, enables only the selected candidate during candidate calls, and restores the model binding and helper flags even on failure. A custom `variant_context(fast)` may be supplied, but it must provide the same restoration guarantee. Run quiescently: temporary module bindings and flags are process-global.

## What is compared

1. Shallow diagnostic sampler clones share read-only model parameters. Their prefill and decode JITs are new; existing production JIT objects are never assigned or cleared.
2. The unchanged, hash-guarded sampler phase adapter encodes the actual request once. Both prefills receive exactly those encoded IDs, image/vision arrays, positions, structural masks, and original scalar key.
3. Decode uses the original hash-guarded `_decode_step` AST, with its raw logits appended to the return. Baseline tokens, masks, positions, EOS state and RNG state are fed to both variants. Only the candidate KV cache differs.
4. Device reductions compare full logits, all cache leaves/cursors, same-teacher-token logprobs, and stored sampled logprobs when the sampled tokens match. Only scalar summaries and at most four first-difference coordinates/values per comparison are copied to the host.
5. The replay stops at the first exact difference. It records prefill/decode phase, token-buffer index, expected KV write interval, numerically ordered cache-layer paths, first coordinates, error counts/magnitudes, source/helper identities and sampling controls. No prompt/image content is written to the report.

`matched_completed` means this instrumented replay reached normal original EOS/length termination without an exact difference. `step_limit_reached` and `time_limit_reached` are inconclusive. The full2048-token request is never shortened to fit those budgets.

## Limits

This is an instrumented per-step replay, not the production while-loop's exact compilation. Adding logits outputs or changing the JIT boundary can change compiler fusion and floating-point results. A cache mismatch identifies the first differing observed write result, not the instruction responsible inside a compiled kernel. The production numerical and speed gates remain required.

Full-cache device reductions are intentionally intrusive and provide no throughput evidence. The wall-time limit is soft and checked at decode-loop boundaries; prefill, compilation, or an outstanding device operation cannot be interrupted safely in-process. The report records elapsed time including those operations. No profiler or training restart is initiated.

## CPU validation

```bash
JAX_PLATFORMS=cpu \
PYTHONPATH=/home/rebecca/controller/four-experiments-20260905/geo3k-east5-v6e32 \
/tmp/geo3k-attention-cpu/bin/python \
/tmp/geo3k-kv-replay-20260908/test_kv_replay.py
```

The fixtures execute the real `SamplerBackend`, original phase/prefill/decode AST and scalar sampling helpers over a row-local fake model. They check exact replay, injected prefill-logit and cache-write faults, bounded stopping, one shared encoding, preserved sampler/request identity, binding/flag restoration and provenance. They are not real-model TPU parity tests.
