# Storage map: us-east5 controller → vis-della migration (2026-10-27)

Where code and experiment data live after the 2026-10-27 cleanup of `rebecca-us-east5-jobman-controller-2` (us-east5-a). Copies: `gs://rebecca_east5/controller-archive-20261027/README.md` (durable) and `/home/rebecca/controller/STORAGE-MAP.md` on the controller.

## 1. Old experiment folders → bucket archive

- Location: `gs://rebecca_east5/controller-archive-20261027/<folder>.tar.zst` (bucket region US-EAST5; only restore inside us-east5, never copy across regions).
- 72 folders, 9.42 GB / 64,140 files on disk → 4.97 GB compressed.
- Each tarball holds the folder at its original relative path under `/home/rebecca/`, made with `tar --one-file-system | zstd -10`.
- Verified 2026-10-27: bucket size = uploaded size for every object, and every object was read back with matching sha256 and a clean `zstd -t`.
- `MANIFEST.jsonl` (same prefix; copy at `/home/rebecca/controller/controller-archive-20261027-manifest.jsonl`): one JSON line per folder with `folder, object, src_bytes, files, tar_zst_bytes, sha256`.
- `EXCLUDED-FILES.txt` (same prefix): 7 files left out because their names suggest secrets (the bucket's project is shared). They are **not** in the archive; they exist only on the controller disk until deleted.
- Local folders were still present on the controller after archiving (deletion not yet done).

Restore one folder (inside us-east5):

```bash
gcloud storage cat gs://rebecca_east5/controller-archive-20261027/<folder>.tar.zst | zstd -d | tar -xf - -C /path/to/parent
```

| Folder | On disk | Files | Archive |
|---|---:|---:|---:|
| `aime26-maxtext-controller` | 0.0 MB | 4 | 0.0 MB |
| `aime26_common_20260902` | 0.0 MB | 6 | 0.0 MB |
| `control-board-unverified-fix-20260908` | 2.7 MB | 12 | 2.2 MB |
| `deepscaler-physics-samples-20261006` | 46.0 MB | 237 | 9.6 MB |
| `deepseek-v41-flash-distill-20261007` | 22.5 MB | 215 | 5.6 MB |
| `disk-archive-20260915` | 2.7 MB | 13 | 0.5 MB |
| `e4b-aime26-maxtext-controller` | 0.0 MB | 10 | 0.0 MB |
| `e4b-aime26-sharded-20260902` | 0.0 MB | 1 | 0.0 MB |
| `e4b-aime26-v6e8-launch-20260902` | 0.0 MB | 5 | 0.0 MB |
| `eval_allocation_20260902` | 5.3 MB | 59 | 4.3 MB |
| `eval_allocation_20260903` | 0.3 MB | 6 | 0.2 MB |
| `eval_allocation_20260904` | 0.3 MB | 5 | 0.2 MB |
| `gemma-eval-rescore-v2-20260916` | 25.2 MB | 38 | 1.3 MB |
| `gemma3-1b-acereason-longshort-easydel-20260910` | 0.1 MB | 18 | 0.0 MB |
| `gemma3-4b-acereason-heldout445-20260910` | 0.0 MB | 12 | 0.0 MB |
| `gemma3-4b-gsm8k-sft-20260910` | 0.1 MB | 28 | 0.0 MB |
| `gemma3-4b-gsm8k-test-eval-20260911` | 0.20 GB | 4,220 | 38.9 MB |
| `gemma3-4b-next-runs-20260910` | 0.11 GB | 2,252 | 29.3 MB |
| `gemma3-posttraining88k-rlvr-20260910` | 0.0 MB | 1 | 0.0 MB |
| `gemma3-posttraining98k-rlvr-20260910` | 0.4 MB | 122 | 0.1 MB |
| `gemma4-26b-gsm8k-20260911` | 0.26 GB | 2,504 | 43.9 MB |
| `gemma4-26b-gsm8k-distilled-sft-20260912` | 68.8 MB | 28 | 14.0 MB |
| `gemma4-base-eval-20260914` | 0.1 MB | 19 | 0.0 MB |
| `gemma4-cot6144-eval-20260919` | 0.16 GB | 856 | 43.5 MB |
| `gemma4-cot6144-eval80-233-20260919` | 0.0 MB | 1 | 0.0 MB |
| `gemma4-deepscaler-dapo-20261008` | 0.19 GB | 60 | 61.9 MB |
| `gemma4-diagnosis-20260916` | 33.3 MB | 82 | 5.0 MB |
| `gemma4-grpo-eval-20260922` | 0.4 MB | 51 | 0.1 MB |
| `gemma4-grpo-stopturn4096-eval-20260925` | 1.5 MB | 26 | 0.2 MB |
| `gemma4-grpo-stopturn4096-fp32-eval-20261003` | 1.1 MB | 49 | 0.1 MB |
| `gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003` | 0.8 MB | 89 | 0.1 MB |
| `gemma4-grpo-stopturn4096-fp32-math500-rlprompt-20261004` | 0.5 MB | 45 | 0.1 MB |
| `gemma4-gsm8k-rl-kl-20261003` | 0.0 MB | 0 | 0.0 MB |
| `gemma4-math-transfer-20260915` | 1.0 MB | 80 | 0.2 MB |
| `gemma4-sft-eval-east5-20260919` | 0.1 MB | 3 | 0.0 MB |
| `gemma4-step1-hf-transfer-20260918` | 0.4 MB | 40 | 0.1 MB |
| `gemma4-step2-hf-transfer-20260918` | 0.0 MB | 12 | 0.0 MB |
| `gemma4-v4-hf-inference-20260919` | 0.11 GB | 2,270 | 28.6 MB |
| `geo3k-8b-ds-v5p64-20261010` | 0.36 GB | 2,010 | 0.30 GB |
| `geo3k-8b-v2-v5p64-20261010` | 0.36 GB | 2,015 | 0.30 GB |
| `geo3k-8b-v3-v5p64-20261011` | 3.49 GB | 13,558 | 2.04 GB |
| `geo3k-8b-v4-v5p64-20261013` | 98.4 MB | 1,530 | 59.6 MB |
| `geo3k-8b-v5-v5p64-20261013` | 97.8 MB | 1,526 | 59.6 MB |
| `geo3k-8b-v5p64-20261009` | 0.80 GB | 4,579 | 0.64 GB |
| `geo3k-xprof-20260909` | 0.0 MB | 0 | 0.0 MB |
| `gptoss-120b-distill-20261007` | 19.4 MB | 211 | 4.8 MB |
| `gsm8k-budget-metrics-20261012` | 1.5 MB | 26 | 0.2 MB |
| `gsm8k-zero-shot-matched-20260915` | 27.6 MB | 70 | 3.8 MB |
| `heldout445-qwen-gemma-20260910` | 0.11 GB | 2,251 | 29.3 MB |
| `heldout445-sft-audit-20260911` | 4.0 MB | 12 | 0.5 MB |
| `host1-followon-20260904` | 0.0 MB | 4 | 0.0 MB |
| `jobman-hf-feature-test-20260919` | 0.2 MB | 63 | 0.0 MB |
| `lmms_eval` | 0.1 MB | 8 | 0.0 MB |
| `math-autostart-20260915` | 32.7 MB | 342 | 1.5 MB |
| `math-transfer-20260915` | 0.27 GB | 7,039 | 68.0 MB |
| `maxtext-pinned-cc79eb8` | 0.16 GB | 1,678 | 92.0 MB |
| `posttraining8k-token-analysis-20260904` | 0.31 GB | 3,393 | 81.7 MB |
| `progress-report-20260909` | 8.0 MB | 25 | 4.4 MB |
| `qwen3-acereason-longshort-20260909` | 43.7 MB | 56 | 42.4 MB |
| `qwen3-acereason-random20k-20260909` | 44.2 MB | 64 | 42.5 MB |
| `qwen3-acereason-tunix-20260909` | 0.15 GB | 2,227 | 70.7 MB |
| `qwen3-base-heldout445-20260909` | 0.3 MB | 22 | 0.1 MB |
| `qwen35-gsm8k-distilled-sft-20260912` | 59.6 MB | 33 | 15.6 MB |
| `qwen35-hf-upload-20260915` | 0.1 MB | 5 | 0.0 MB |
| `rollout-comparison-20261009` | 1.27 GB | 4,088 | 0.67 GB |
| `sft-repetition-diagnosis-20260919` | 96.0 MB | 1,840 | 23.0 MB |
| `skypilot-migration` | 0.6 MB | 76 | 0.1 MB |
| `tpu-utilization-20260917` | 2.3 MB | 265 | 0.4 MB |
| `tpu-vero-eval-asia-v6e64` | 5.5 MB | 983 | 1.8 MB |
| `visualprobe-10mpx-smoke-20261014` | 0.32 GB | 72 | 0.12 GB |
| `visualprobe_seed3411_merged` | 7.2 MB | 3 | 0.1 MB |
| `vllm-eval-reruns-20260916` | 41.1 MB | 587 | 2.0 MB |

Not archived on purpose: `snap` (Ubuntu system folder), `wandb` (may still be in use), `jax_cache`, `nltk_data`, dot-folders (`.venvs`, `.local`, `.cache`, `.config`, `.claude`, `.codex`).

## 2. Folders kept on the controller (to move to vis-della)

Referenced by an enabled systemd unit/timer, the central recovery config or `pool.json`, or modified since 2026-10-20:

`chris-domain-mix-20261011`, `controller`, `deepseek-v41-flash-domains-20261023`, `eval-autostart-20260916`, `gemma4-26b-a4b-base-aime26-completion-20261026`, `gemma4-26b-a4b-base-math500-minerva4-20261027`, `gemma4-base-deepscaler-eval-asia-20261005`, `gemma4-base-sampling-gsm8k-east5-helper-20261020`, `gemma4-base-sampling-gsm8k-euw4-20261016`, `gemma4-behavior-sampling-east5-20261009`, `gemma4-behavior-scoring-east5-20261016`, `gemma4-e4b-aime26-minerva4-20261026`, `gemma4-e4b-base-aime26-20261026`, `gemma4-e4b-it-aime26-repro-20261025`, `gemma4-e4b-math500-minerva4-20261026`, `gemma4-eval-minishards-20260919`, `gemma4-gsm8k-r1-kl-20261002`, `gemma4-openr1-math-sft-20261022`, `gemma4-posttraining98k-sft-20261020`, `gemma4-pt98k-sft618-heldout-rollouts-20261021`, `gemma4-rlzero-behavior-sampling-20261023`, `gemma4-rlzero-behavior-scoring-20261023`, `gemma4-rlzero-beta0-gsm8k-eval-20261023`, `gemma4-sft80-rlvr-step153-eval-20261004`, `geo3k-parity-20260919`, `grpo-gsm8k-20260912`, `gsm8k-distilled-6144-20260916`, `ngu-section5-20260916`, `nrp-llm-distill-20261022`, `openr1-math-sft-20261022`, `posttraining98k-audit`, `queue-recovery-20260914`, `qwen35-4b-deepscaler-grpo-20261009`, `qwen35-4b-gsm8k-cot6144-sft-20261012`, `qwen35-4b-gsm8k-cot6144-sft-euw4-20261012`, `qwen35-4b-gsm8k-grpo-20261012`, `qwen38-27b-vero-chartqa-20261023`, `qwen38-27b-vero-sft-traces-20261024`, `repo`, `reviews`, `storage-cleanup-20261025`

## 3. Code on GitHub (all repos private)

Clone these on vis-della instead of copying `~/repo`.

| Repo | Branches pushed 2026-10-27 | Notes |
|---|---|---|
| `chenyenru/sft-rl-code` | `gemma4-posttraining98k-sft`, `gemma4-posttraining98k-sft-eval`, `openr1-math-full-sft`, `qwen35-deepscaler-grpo-jax-cache-manifest`, `qwen35-grpo-resident`, `rlzero-behavior-sampling`, `rlzero-beta0-gsm8k-eval` | Former local worktrees `~/repo/sft-rl-code-*`. `main` unchanged (e2eeb7a). |
| `chenyenru/sft-rl-code` | `wip/main-deepscaler-dapo-20261027` | Uncommitted deepscaler-dapo edits from the main checkout, on top of main. |
| `chenyenru/maxtext` | `sft-rl/keep/<sft-rl-code branch>` (6), `wip/main-deepscaler-dapo-20261027` | Fork commits the sft-rl-code branches' submodule pointers need. `sft-rl/main` unchanged. |
| `chenyenru/tunix` | `sft-rl/keep/<sft-rl-code branch>` (6) | Same, for tunix. `sft-rl/main` unchanged. |
| `chenyenru/jobman` | `wip/controller-snapshot-20261027` (2afca3a) | The exact Jobman code the controller ran (was uncommitted on top of `fix/spot-preemption-node-gone`). Install with `pip install -e`. |
| `chenyenru/qwen3vl-tpu`, `qwen3vl-tpu-configs`, `tpu-vero-eval` | already on GitHub | Uncommitted 17-line edit to `tpu-vero-eval/examples/eval_qwen3vl_tpu.sh` deliberately not saved (user, 2026-10-27). |

`~/repo/_upstream/` (maxtext, tunix copies) is upstream code only; re-clone from AI-Hypercomputer/maxtext and google/tunix if needed.

```bash
git clone --recurse-submodules git@github.com:chenyenru/sft-rl-code.git
git -C sft-rl-code worktree add ../sft-rl-code-openr1-math-sft openr1-math-full-sft
git -C sft-rl-code-openr1-math-sft submodule update --init
git clone -b wip/controller-snapshot-20261027 git@github.com:chenyenru/jobman.git
```

## 4. Unchanged elsewhere

- Checkpoints and model artifacts stay in their regional buckets as before (not touched by this cleanup).
- Nothing was published to Hugging Face.
