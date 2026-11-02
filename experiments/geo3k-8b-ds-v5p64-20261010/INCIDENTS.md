# Incidents — qwen3vl-8b-geo3k-ds-v5p64-20261010

## 2026-10-10 step-1 NaN (attempts 7202cb93, 970129f0)
- Both attempts: coordinated finite gate failed before optimizer step 1 (loss, grad_norm, ratio NaN on all ranks). No optimizer mutation, no checkpoint.
- Ruled out by inspection: dynamic-sampling selection/subsetting (reproduced from sample dumps: rank 0 54 informative, kept mean 0.003, identical to the log); behavior logps (validated finite before training); ratio overflow (clipped exponent); token-count division (clipped); extra <|image_pad|> in completions (vision feature gather clamps).
- 970129f0 ran with QWEN3VL_DEBUG_NONFINITE=1; the NaN reproduced at a non-first micro-step of logical batch 1, but the diagnostic crashed (list.index on dicts holding arrays) before logging details.
- 8eb05ca1 (09:10 UTC, fixed diagnostic): optimizer step 1 finite. The diagnostic forces a host sync on every micro-step's loss/aux; with it the NaN did not occur -> suspected asynchronous-dispatch race in the micro-step loop, not data. The diagnostic stays on (read-only; same objective). If a NaN recurs it logs the failing micro-step's per-host details and fails, and the supervisor retries.

## 2026-10-10 19:38 UTC stopped by user decision
- Stopped at optimizer step 96 (durable checkpoint step 80; held-out 341/343/328/335/343 at steps 0/20/40/60/80, no NaN after the diagnostic was enabled). Replaced by qwen3vl-8b-geo3k-v2-v5p64-20261010. Lifecycle PAUSED, supervisor disabled, PAUSE file says do not resume.
