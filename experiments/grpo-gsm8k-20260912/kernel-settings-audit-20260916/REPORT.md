# Gemma4-26B-A4B GRPO kernel audit

The MoE packing correction is implemented and CPU-tested, but not TPU-validated. This audit found a second reproducible actor/inference mismatch in expert routing, plus gaps in runtime configuration and long-completion validation. No TPU launch or production run was performed during this audit.

## Confirmed routing mismatch and correction

The actual actor selects top-8 experts from logits, computes softmax in FP32, casts selected probabilities to BF16, then normalizes those selected probabilities. The pinned inference kernel computes softmax in the input dtype (BF16) and selects top-8 from the rounded probabilities. Small distinctions in logits can disappear before selection, changing expert identities.

`reproduce_routing.py` executes routing code extracted from the hash-verified r3 sources. On 256 deterministic synthetic BF16 logit rows (128 experts, seed42, standard deviation0.01), 235 rows select different expert sets. This is a counterexample, not an estimate of the frequency in real model activations. See `routing-reproduction.json`.

`../gemma_kernel_contract.py` gives only this Gemma smoke a private copy of the pinned fused kernel with actor-equivalent routing. All other kernel operations remain intact; the original tpu-inference module and other model paths remain unchanged. Source hashes are checked before installation. Tests compare expert identities and weights exactly against the actual actor implementation at three logit scales and at ties. Installed binding, unsupported overrides and private-source artifacts are also tested.

## Kernel settings reviewed

| Area | Finding and validation |
|---|---|
| MoE physical sharding | Requested rollout TP2/EP16 resolves to mesh data1, attn_dp1, attn_dp_expert4, expert4, model2, dcp1, pcp1. Runtime-patched `use_ep` uses tpu-inference's compound EXPERT axis, spanning32 chips. Attention-head sharding is8 and attention-batch sharding4. The transfer now follows that actual consumer, including when the literal attn_dp_expert axis has size1. Functional CPU tests cover both mixed and model-axis-only meshes. |
| MoE packing/padding | Each EP consumer sees the full MLP width. Gate/up are global halves; source704 is globally padded to1024, and the down projection uses matching zeros. Matching the original native loader alone was insufficient because that loader interleaves per stored TP shard. Old-layout negative controls fail the expert-function comparison. |
| Routing | The distinct expert-selection/precision mismatch above is corrected without changing actor dtype or normalization. Random-routing and approximate-top-k overrides are rejected before imports; environment values are recorded. |
| Activation and expert scale | Both model paths select tanh-approximate GELU and linear up projection. Expert scales are present: actor applies them to routing weights, while fused inference applies them to the down projection when `fuse_expert_scales=False`. These are algebraically equivalent, but BF16 rounding/fusion and collective reduction order still require full-model TPU parity. No threshold was relaxed to conceal this difference. |
| Attention pattern and window | Gemma has25 local and5 global layers in a repeating five-local/one-global pattern. Local RPA receives sliding window1024; global RPA receives no window. The actual MaxText call is executed with a captured kernel boundary in the tests. Splash and RPA window predicates agree at positions0,1023,1024,1279, including the oldest retained token. |
| Head geometry, GQA and K/V | Local head dimension256, global512; query heads16. Local KV heads8 stay8; global2 are repeated to8 for the attention mesh. Gemma26B shares the K/V projection in global layers, not across layers (`num_kv_shared_layers=0`). Actual cache-spec code selects local/global dimensions from HF layer types. The runtime guard verifies HF geometry and permitted KV expansion. |
| RoPE and attention scale | Local RoPE theta10000/full rotary; global theta1000000/quarter rotary. Both paths share the same MaxText projection/norm/RoPE implementation. Query pre-attention scalar and RPA softmax scale are1.0; adding a generic inverse-square-root scale would change this Gemma implementation. Guard compares actual actor/adapter settings. |
| Cache groups and block tables | The r3 logs explicitly report one KV-cache group at initial allocation and both weight syncs. The adapter collapses metadata dictionaries to one layer, which would be unsafe for independent groups. The next smoke rejects group count other than1. This is a latent configuration hazard, not evidence of the r3 failure. Prefix-cache reset and KV recreation exist in weight sync. |
| Precision and output head | Actor/adapter semantic settings are compared, including BF16 weight/compute dtype, matmul precision, normalization, tied embeddings, output-logit normalization and softcap30. RPA does not implement attention-logit softcap here; current value is None and non-None is rejected. Quantization and KV quantization remain disabled. TPUModelRunner stores cache dtype as `torch.bfloat16`; guard handles that actual API type. |
| Actor forward/backward kernels | Resolved global/local Splash forward and backward tiles are256, dividing1280. Fused backward and Tokamax Splash are disabled. Preflight previously checked only forward tile sizes; it now validates backward tiles and kernel selectors too. Training GMM's numerical backward and optimizer update are still TPU-unverified. |
| Diagnostic log probabilities | Exact tpu_runner and sampling source show `raw_logprobs` uses unprocessed logits; processed mode applies temperature/top-k/top-p. Effective runner mode is checked, independent of requested kwargs. Diagnostic log probabilities are still removed before GRPO consumes output. |

## Validation gaps repaired

- The old parity probe checked only the first64 generated tokens. It now teacher-forces all valid tokens (up to1024) of the first16 completions, with the same256+1024 tensor shape and unchanged generation protocol. Both first64 and full-completion comparisons retain mean0.05, p99 0.25,max1.0 nat limits. A late-token corruption regression now fails correctly.
- The audit records the count of scored positions beyond the1024-token local window. Short completions do not establish window-crossing coverage; a zero count remains explicit.
- The saved trainer/sampler configuration pair was identical and did not describe the adapter's derived inference settings. Actual adapter configuration, physical mesh, backend contract, private effective kernel source and their hashes are now saved before generation.
- Runtime provenance includes the custom helper sources and effective kernel artifacts. W&B provenance logging follows whichever process owns the W&B run; cloud worker0 need not be JAX process0 (r3's W&B owner was worker6).
- Source reconstruction checks the effective runtime patches, not only the source archives. `maxtext.layers.moe` and `tpu_inference.runner.kv_cache_manager` were reconstructed using `runtime_patch.py`, and both match r3's recorded hashes. `source-verification.json` distinguishes matched runtime modules from archive files not observed loaded.

## Validation and remaining limits

Focused CPU/source-contract tests pass (see `tests.log`, `install-test.log`, `config-test.log`, `ep-axis-tests.log`, `backward-config-test.log`, `backend-tests.log`). These exercise actual extracted actor routing, actual attention call construction, mask boundaries, the private runtime binding, transfer semantics, configuration rejection and parity failure detection. They do not execute TPU Pallas GMM/RPA collectives.

The prepared r4 manifest is updated. Nothing was dispatched. Required remaining evidence: exact-topology full-model parity before and after one measured optimizer update; sensible generated text and rewards; successful reference scoring and backward; actual memory use. Prior retry stopped because the exact TPU was DELETING; this audit does not claim a fresh capacity check. Production remains blocked until the full smoke passes.
