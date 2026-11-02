# Quick base-model performance estimate

User accepted one completion per problem on a fixed random subset of 1,000 problems. The full 32-sample run is stopped; its 256 completed responses remain preserved separately in the parent directory.

`protocol-quick-v1.json` includes all 1,000 source indices (Python Random(1), without replacement, sorted), model/dataset revisions, prompt hashes, sampling and engine settings. One smoke problem is followed by batches of up to 32 distinct problems, with one response each. Temperature 0.7, top-p 0.8, 8,192 new tokens, same reference template and verifier, BF16 MaxText/vLLM on the requested v6e-8. Engine seed 1; request seeds unsupported by TPU JAX and unset.

Report sampled accuracy (correct/1,000), truncations and extraction fallbacks. This does not estimate pass@32. Old multi-sample results are not mixed into this run.

`controller.py` preserves completed problem JSONs locally and logs a separate W&B run. The same exclusive scheduler claim is retained; there is only one active worker. First output must pass smoke review before subsequent batches. Replacement runtime/access remains a fail-closed recovery prerequisite, as in the parent recovery contract.
