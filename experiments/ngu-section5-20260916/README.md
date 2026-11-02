# Qwen3-4B-Base: Section 5 Deepscaler difficulty evaluation

User scope: untrained base model evaluation only, using MaxText + vLLM on the explicitly selected Europe v6e-8. No RL training or AIME/BRUMO evaluation is launched.

Current protocol: `protocol-v4.json`. Earlier versions did not produce generations; v3 isolated the reference scorer's exact dependencies (SymPy 1.14.0, ANTLR 4.11.0) from MaxText's incompatible ANTLR 4.9.3. v4 uses engine seed 1 with per-request seed None because TPU JAX rejects per-request seeded sampling. Reference scorer parity checks pass.

Source: https://arxiv.org/html/2609.13443 Section 5, Appendix D.2, Figure 16. Model and dataset revisions, source hashes, fully rendered template, all sampling arguments and backend settings are in the manifest.

Important reference discrepancies: the public repository's current training shell script selects Thinking-2507 with 16,384 responses, while Section 5 specifies 4B Base with 8,192 responses. Its example difficulty-generation shell scripts use 1.0/1.0; Appendix D.2 specifies 0.7/0.8 for the initial model. This evaluation follows the paper for model/length/sampling and the reference base-generator implementation for template, seed 1, model EOS and verifier. Exact historical seed/template provenance is not recoverable from the paper alone, so bitwise reproduction is not claimed.

10,000 input problems, 32 completions each. All original rows retained. Maximum rendered prompt is 1,531 tokens. No extra system or thinking prompt. Scores: correct/total completions (mean pass@1), solved/total problems (empirical pass@32); report truncations and full-output extraction fallbacks separately. Generated text and token IDs saved per problem.

Worker uses a committed local Orbax checkpoint converted from pinned HF base weights. The converter schema is named qwen3-4b because its base alias is unsupported; architecture configurations are identical. The explicit local source directory prevents substitution of instruct weights.

Runtime: one exclusive Jobman external claim; tracked worker wrapper; `worker.log`, atomic `worker-status.json`, `progress.json`; persistent controller collects deterministic completed problem files to local `results/` and logs W&B. No GCS reads, writes, listings, or cross-region copies. Public model download and converted weights can be reconstructed. No training state exists.

The first 32 completions pause for smoke review. No full-run continuation until `smoke-approved.json` matches the manifest hash. A changed or lost resource identity blocks dispatch; worker failure is surfaced rather than blindly repeating the same failing configuration. Replacement SSH/runtime staging is an explicit recovery prerequisite.

Previous inference owner was conclusively failed (exit 1, absent child, idle devices); terminal evidence and its saved outputs are retained in `takeover-evidence.json` and `displaced-results.json`. Its shard remains pending; its automatic target was removed only for the slot explicitly reassigned by the user.
