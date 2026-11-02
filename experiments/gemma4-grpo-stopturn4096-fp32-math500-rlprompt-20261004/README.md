# LABELED VARIANT: fp32 stop-turn GRPO step 233, MATH-500 with the RL training prompt

- **Jobman experiment:** `gemma4-grpo-stopturn4096-fp32-math500-rlprompt-20261004`, on `zhuangl-v5p-64`, requested by the user on 2026-10-04. It is cloned from `../gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003`, the GSM8K RL-prompt eval (1,160/1,319 = 87.9%).
- **Prompt:** the RL training system prompt, then a blank line, then the MATH-500 problem as the user turn. The standard MATH-500 suffix ("Please reason step by step, and put your final answer within \boxed{}.") is NOT added, because it conflicts with the system prompt's `<answer>` instruction.
- **Extraction (labeled change):** if `<answer>...</answer>` is present, its last block is scored as `$\boxed{content}$`; otherwise the full text is scored. Then the unchanged Math-Verify scorer runs: Latex+Expr extraction, `no_fallback`, `first_match`. Both the prompt and the extraction are recorded in the protocol, giving it its own hash.
- **Unchanged:** checkpoint `actor/233`, evaluated in bf16; greedy decoding; 6,144 new tokens; 2,048 prefill; stops [eos, `<turn|>`]; the MATH-500 data in the same normalized file as the base and SFT evals.
- **Shards:** 32 problems each (`per_device_batch_size` 1.0, decode batch 32). Generations and per-token log-probs are saved.
- **Comparability:** results are not directly comparable to the standard-protocol MATH-500 numbers for base and SFT, because those used the plain problem plus the `\boxed{}` suffix.
