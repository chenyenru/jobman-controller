# Qwen GSM8K-only training: MATH transfer evaluation

User-authorized comparison: Qwen3.5-35B-A3B-Base versus its GSM8K SFT step934.

## Protocol

See `qwen-base/protocol.json` and `qwen-sft/protocol.json` for exact checkpoint URIs, model/data revisions, evaluator/template/prompt hashes, decoding, stops, scoring and backend configuration. Their only differences are checkpoint identity, its load-path CLI override, and the resulting protocol hash.

- MATH test: 500 out of 5000, proportional stratification by level/subject with largest remainders; Python Random(42) sample then shuffle. `selection.json` retains counts and sampling recipe.
- Zero demonstrations; sole user message is the full question plus a request for step-by-step reasoning and a boxed final answer. Native Qwen training template, no system message, appended `<think>`.
- Greedy, one generation, 2048 new tokens, 2048 prefill allocation, 4096 total. Longest actual prompt1414 tokens; no prompt truncation.
- EOS/turn stop IDs248044 and248046; completion-only slicing; no stop strings.
- BF16 weight and compute, no KV quantization; MaxText OfflineEngine EP8 TP1; eight decode slots/eight submitted examples.
- Math-Verify0.9.0; LatexExtractionConfig and ExprExtractionConfig, no_fallback, first_match; verify(gold,pred). All500 gold solutions parse; fraction/radical equivalence and negative/unparsed controls pass.
- 42 selected questions contain Asymptote diagram source, retained as text for both models; report this subgroup separately.
- First8 samples are smoke tests; retain their outputs in full500 without regeneration.

## Placement

The warm east5 v6e-8 has the exact existing Qwen checkpoints/runtime. `start_when_ready.py` waits for the prior GSM8K monitor to finish archive validation and release ownership, then checks exclusive ownership and every device before claiming and launching the base smoke. The tracked `smoke_gate.py` runs both eight-example smokes, checks actual rendered prompts and decoded text against saved tokens, stop behavior, resolved runtime configuration, and independently recomputed mathematical scores. It saves all smoke text as review evidence. It launches production only with a passing `smoke-reviewed.json` for each exact protocol; any failure blocks continuation without retries or protocol changes.

Controller status: `launch-status.json`, `qwen-monitor-status.json`, `qwen-inspection.json`.
Services: `math-transfer-await-gsm8k-20260915`, `math-transfer-qwen-monitor-20260915`.

The exact Qwen SFT step934 native checkpoint is now private on Hugging Face at `dureduck/qwen3.5-35b-a3b-gsm8k-sft-step934`, pinned revision `549b74c9a5e67dd7d864bffd33d579278ffb19fe`. All221 files (126774650297 bytes) were SHA256 verified. Upload receipts and the source manifest are retained in `/home/rebecca/qwen35-hf-upload-20260915/`.

The verified idle Europe v6e-8 is exclusively claimed for parallel SFT production. `europe_driver.py` checks frozen protocol equality and requires every smoke completion token and score to match the original east5 SFT smoke before handoff. It stops only the old controller's future SFT submission, preserving base inference. `parallel_monitor.py` then finalizes each checkpoint and releases each TPU independently; `compare.py` creates the paired report after both are verified. The driver status is `europe-sft/driver-status.json`.

The first central v6e-32 candidate had another user's active training process and was not taken over. The Europe setup required `loginctl enable-linger rebecca` so tracked user services survive SSH disconnects.

## Durability

Mini-batches and logs remain on producing local disk. Final outputs are aggregated into one local archive per checkpoint and copied once to the controller, SHA256 checked, and independently rescored before ownership release. No evaluation GCS writes/ClassA operations. Partial local outputs survive process restarts but may be lost if the VM is deleted/preempted; final controller archives are the durable results.
