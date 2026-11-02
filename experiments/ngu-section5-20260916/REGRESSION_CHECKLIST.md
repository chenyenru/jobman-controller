# Evaluation regression checklist

- [x] Base checkpoint pinned; never substitute Thinking/Instruct weights.
- [x] Paper D.2 base difficulty sampling (0.7/0.8) takes precedence over current repository example (1.0/1.0).
- [x] Reference template copied exactly; zero-shot, no system/thinking prefix.
- [x] All 10,000 rows selected; maximum rendered prompt 1,531 tokens, below 2,048.
- [x] New-token budget 8,192 separate from total context 10,240.
- [x] EOS 151643 only, matching base generator; no unrequested im_end stop.
- [x] TPU JAX rejects per-request seeds: engine seed 1 retained, request seed None explicitly disclosed in v4.
- [x] Model and dataset immutable revisions; template, dataset, evaluator, backend hashes saved.
- [x] MaxText converter base alias unsupported; identical qwen3-4b architecture schema with explicit pinned base weights.
- [x] Reference scoring isolated in its own environment: SymPy 1.14.0 and ANTLR 4.11.0; MaxText retains ANTLR 4.9.3. Five parity examples passed against reference MathVerifier.
- [x] Exact failed prior worker verified stopped; outputs preserved, old claim fenced, displaced work pending.
- [x] One exclusive placement; tracked wrapper, atomic status, durable worker log.
- [x] MaxText-vLLM engine loads the committed checkpoint.
- [x] Engine generates text.
- [x] First problem's 32 outputs reviewed for prompt, stop, length, diversity and score behavior.
- [x] Full evaluation released after smoke.

No GCS operations. Public source downloads and converted weights remain on worker-local disk; completed result files are copied to the controller using deterministic filenames. Spot recovery may repeat the last uncopied problem. Replacement-runtime/SSH trust prerequisites are explicit blockers; the monitor must not infer availability from cloud READY alone.
