# Qwen3-4B-Base AIME 2025 comparison

User requested testing the Table 2 base-model figure, 7.63% pass@1. All 30 AIME 2025 questions, 64 stochastic completions per question (1,920 total), temperature 0.7, top-p 0.8, 8,192 new tokens, zero-shot reference qwen_instruct_user_boxed_math template, same isolated reference MathVerifier, MaxText/vLLM BF16 on the previously used Europe v6e-8.

Protocol provenance limitation: Section 5 states 64 initial-evaluation samples and Appendix D.2 states temperature/top-p 0.7/0.8. Exact generation provenance of Table 2's 7.63% is unresolved. The authors' published 32-sample dataset e3ea56c6ad386c4d858789f5d17dbce34493b1c6 instead contains 22/960 correct (2.2917%) and explicitly records temperature/top-p 1.0/1.0. Its complete original rows and an audit are preserved locally. This run follows the paper's stated base settings rather than labeling an inconsistent public script a verified Table 2 reproduction.

Current manifest: protocol-aime-v1.json. Model revision 906bfd4b4dc7f14ee4320094d8b41684abff8539, step 0. Dataset revision c968739ed3b8d0f1f35c1612525ef1484f08b267. Engine seed 1; per-request seeds unsupported by TPU JAX and unset. No generation budget reduction. EOS 151643, no extra stop strings. Compute, weights and KV cache BF16.

One logical external claim; all devices verified idle before claim. Tracked worker wrapper and atomic heartbeat. Smoke gate before full evaluation. Controller preserves results per problem and logs authenticated W&B. Same runtime/dependency regression fixes as the parent experiment; reference math scoring runs separately with SymPy 1.14.0 / ANTLR 4.11.0, engine retains ANTLR 4.9.3. No GCS operations. Recovery contract inherits parent's explicit fail-closed requirement for replacement identity, trusted access and exact runtime verification; automatic fresh-host staging is unsupported and must be reported as a blocker.

Report correct/1920 and mean pass@1, 64 samples/problem, truncations and extraction fallbacks. A numerical difference from 7.63% alone does not identify its cause, given unresolved source protocol provenance and GPU/TPU numerical/RNG differences.
