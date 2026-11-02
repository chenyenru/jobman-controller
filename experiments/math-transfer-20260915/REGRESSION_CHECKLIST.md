# MATH transfer regression checklist

- [x] Freeze 500 unique held-out questions before inference; proportional level/subject strata and seed 42.
- [x] Parse every reference with the pinned mathematical scorer; equivalent fraction/radical and negative/unparsed controls pass.
- [x] Inspect rendered native Qwen template and thinking prefix; no demonstrations/system message.
- [x] Assert every prompt fits 2048 tokens without truncation.
- [x] Validate fully resolved BF16, EP8, no KV quantization runtime configuration.
- [x] Smoke both exact checkpoints with 2048 new tokens / 4096 total allocation.
- [x] Inspect completion-only slicing, native EOS/turn stops, generated text and scoring.
- [ ] Confirm immutable protocol hash accompanies every committed batch.
- [x] Full inference only after smoke-reviewed receipt for matching protocol hash.
- [ ] Independently recompute scores, paired changes and uncertainty; preserve archives before claim release.

Known previous failures: EOS-only continuation pollution; incorrect completion slicing; comparing different Qwen parent variants; confusing total tokens with new tokens; reporting KV capability as actual dtype. This evaluator retains the corrected native terminators, prefix assertions, exact Base parent and explicit precision.

- Scoring must run in an isolated process: Math-Verify ANTLR4.13 conflicts with MaxText OmegaConf ANTLR4.9. The first smoke failed during imports before generation.

- Worker file-descriptor soft limit must be at least65536. The next smoke failed during TPU initialization with eventfd/open-file exhaustion under the systemd default limit; no generations were produced.

## Checkpoint portability and parallel launch

- [x] Upload SFT step 934 to private Hugging Face repository; verify all 221 file SHA-256 hashes.
- [x] Download pinned HF revision on Europe and independently verify all checkpoint hashes.
- [x] Match Europe runtime and evaluation protocol to east5, disclosing checkpoint location and evaluator provenance differences.
- [x] Verify all eight Europe smoke prompts, completion tokens, decoded answers, stops, and scores exactly match original SFT smoke.
- [x] Submit full SFT on Europe and retain base on east5; start tracked parallel monitor.

Evidence: `qwen-base/smoke-reviewed.json`, `europe-sft/qwen-sft/smoke-reviewed.json`, `europe-sft/driver-status.json`. Full-result audit and paired comparison remain pending.
