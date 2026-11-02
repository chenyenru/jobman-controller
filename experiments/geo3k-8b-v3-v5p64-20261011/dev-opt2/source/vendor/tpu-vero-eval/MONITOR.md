# Eval Job Monitor

## Quick Commands

```bash
# Check all my jobs
squeue -u lc1556 -o "%.10i %.20j %.8T %.10M %.6D %.4C %.20R"

# Watch a specific job's SLURM output (replace JOB_ID)
tail -f slurm/output/output_JOB_ID.log

# Watch a specific job's eval log (replace LOG_DIR)
tail -f /scratch/gpfs/ZHUANGL/lc1556/lmms_eval/logs/LOG_DIR/lmms_eval_*.log

# Cancel a job
scancel JOB_ID

# Check job details
scontrol show job JOB_ID

# Check all 3 active jobs at once
sacct -j 4687585,4687586,4687587 --format=JobID,JobName,State,Elapsed,ExitCode
```

---

## Active Runs

### Run 3 — Full eval with MIA-Bench format fix (2026-02-12)

**What changed since Run 2 (previous full run):**
- CRITICAL fix: MIA-Bench judge prompt format now shows correct number of component slots with actual weights (was hardcoded to 2 slots, causing ~67% of samples to lose component scores)
- HIGH fix: MIA-Bench score parser now only reads first sentence (was matching garbage from explanation text)
- Grammar fixes in judge prompt ("first second" → "first, second")
- Judge max_tokens: mia_bench 1024→4096, mm_mt_bench 2048→4096
- Graceful shutdown for vLLM judge engine (no more "EngineCore died" errors)

| Model | Job ID | Status | SLURM Log | Eval Log Dir |
|-------|--------|--------|-----------|--------------|
| Qwen2.5-VL-7B | **4687585** | PENDING | `slurm/output/output_4687585.log` | TBD |
| Qwen3-VL-8B | **4687586** | PENDING | `slurm/output/output_4687586.log` | TBD |
| Qwen3-VL Reasoning | **4687587** | PENDING | `slurm/output/output_4687587.log` | TBD |

**Launch commands:**
```bash
# qwen25
sbatch --export=ALL,MODEL_NAME=qwen25vl-zero-shot-new-domain,NUM_GPUS=2,JUDGE_BACKEND=engine,CHARXIV_JUDGE_GPU_MEMORY_UTILIZATION=0.85,VLLM_JUDGE_MAX_NUM_SEQS=64 examples/eval_model.sh
# qwen3 zs
sbatch --export=ALL,MODEL_NAME=qwen3vl-zero-shot-new-domain,NUM_GPUS=2,JUDGE_BACKEND=engine,CHARXIV_JUDGE_GPU_MEMORY_UTILIZATION=0.85,VLLM_JUDGE_MAX_NUM_SEQS=64 examples/eval_model.sh
# qwen3 reasoning
sbatch --export=ALL,MODEL_NAME=qwen3vl-reasoning-new-domain,NUM_GPUS=2,JUDGE_BACKEND=engine,CHARXIV_JUDGE_GPU_MEMORY_UTILIZATION=0.85,VLLM_JUDGE_MAX_NUM_SEQS=64 examples/eval_model.sh
```

**Expected results (based on limit=15 test):**
| Metric | Before fix | After fix (limit=15) | Reference |
|--------|-----------|---------------------|-----------|
| MIA-Bench (Qwen3-VL-8B) | 0.6933 | **0.9400** | 91.1 (report) |
| MM-MT-Bench (Qwen3-VL-8B) | 7.5333 | 6.4000 (high variance, n=15) | 7.7 (report) |
| MMIFEval Overall (Qwen3-VL-8B) | 0.7815 | 0.8107 | ~64.6 (GPT-4o ref) |

---

## Results Log

### Run 2 — limit=15 tests (2026-02-12, debug runs)

**Run 2b — after format fix (18:00)**
Log dir: `qwen3vl-zero-shot-new-domain-20260212_180048-20260212_180048`

| Task | Metric | Value |
|------|--------|-------|
| mia_bench_qwen3vl_zs | gpt_eval_score | **0.9400** |
| mm_mt_bench_qwen3vl_zs | macro_average_score | 6.4000 |
| mm_mt_bench_qwen3vl_zs | micro_average_score | 6.4000 |
| mmifeval_qwen3vl_zs | mmifeval_c_level_accuracy | 0.7774 |
| mmifeval_qwen3vl_zs | mmifeval_overall_accuracy | 0.8107 |
| mmifeval_qwen3vl_zs | mmifeval_p_level_accuracy | 0.0000 (no P-Level in first 15) |

**Run 2a — before format fix (17:02)**
Log dir: `qwen3vl-zero-shot-new-domain-20260212_165736-20260212_165736`

| Task | Metric | Value |
|------|--------|-------|
| mia_bench_qwen3vl_zs | gpt_eval_score | 0.6933 |
| mm_mt_bench_qwen3vl_zs | macro_average_score | 7.5333 |
| mm_mt_bench_qwen3vl_zs | micro_average_score | 7.5333 |
| mmifeval_qwen3vl_zs | mmifeval_c_level_accuracy | 0.8262 |
| mmifeval_qwen3vl_zs | mmifeval_overall_accuracy | 0.7815 |
| mmifeval_qwen3vl_zs | mmifeval_p_level_accuracy | 0.0000 (no P-Level in first 15) |

### Run 1 — Previous full runs (before investigation, 2026-02-11)

| Model | MIA-Bench | MM-MT-Bench (macro) | MM-MT-Bench (micro) | MMIFEval (overall) |
|-------|-----------|--------------------|--------------------|-------------------|
| Qwen2.5-VL-7B | 0.6925 | 5.87 | 5.92 | 0.48 |
| Qwen3-VL-8B | 0.7835 | 7.80 | 7.76 | 0.616 |
| Reasoning | 0.7552 | 7.43 | 7.48 | 0.672 |

Job IDs: 4610733 (qwen3), 4610734 (qwen25), 4610735 (reasoning)

### Run 0 — Failed runs (2026-02-09)

Failed due to missing `Qwen/Qwen3-8B` tokenizer in offline mode.
Job IDs: 4591072, 4591073, 4591074

---

## Reference Scores

| Model | MIA-Bench | MM-MT-Bench | Source |
|-------|-----------|-------------|--------|
| Qwen2.5-VL-7B | 83.6 | 5.9 | Qwen3-VL report (arxiv 2511.21631, Table 4) |
| Qwen3-VL-8B | 91.1 | 7.7 | Qwen3-VL report (arxiv 2511.21631, Table 4) |

---

## File Paths

| Path | Description |
|------|-------------|
| `slurm/output/output_{JOB_ID}.log` | SLURM stdout/stderr |
| `/scratch/gpfs/ZHUANGL/lc1556/lmms_eval/logs/{MODEL_NAME}-{TS}/` | Eval log directory |
| `{log_dir}/lmms_eval_*.log` | Main eval log |
| `{log_dir}/*_samples_{task}.jsonl` | Per-sample output with scores |
| `{log_dir}/*_results.json` | Aggregated results JSON |
| `report.md` | Score gap investigation report |
| `examples/eval_model.sh` | Eval launcher script |
