# Review request: KL-off RL-Zero controllers, v6e-64 EP32 layout, base T=1 sampling helper (2026-10-20)

Context: Gemma 4 26B-A4B GRPO on GSM8K from the base model with KL off (beta=0), two independent runs (r1, r2) with identical recipe
and seed, launched by Jobman controllers on spot TPUs (us-east5). Plus a base-model T=1 behavior-sampling eval split between a
europe-west4 experiment and a us-east5 helper. Full sources live under /home/rebecca/grpo-gsm8k-20260912/{rlzero-beta0-fp32-20261016,
rlzero-beta0-fp32-r2-20261019} and /home/rebecca/gemma4-base-sampling-gsm8k-{euw4-20261016,east5-helper-20261020}.

Files here (diffs against the proven predecessor each change came from):
01 kernel contract now allows rollout expert parallelism EP32 (v6e-64, 64 chips). Previously EP 4/8/16.
02 layouts: v6e-64 layout (FSDP16 x CP2 x TP2, micro 2, accumulation 16, rollout EP32 x TP2, 2048 KV blocks); KV capacity check now
   derives attention groups = devices//8 (EP/4) instead of a fixed 4.
03 controller: multi-topology (host count per node), unvalidated-layout disable/validate, slice priority between r1/r2
   (borrow, wait, hand over at a committed checkpoint), stale-capacity_policy fix, re-enable of disables caused by fixed bugs.
04 entry: topology-generic devices, beta==0 assertion, budget hooks kept.
05 kloff_priority.py: leader = more optimizer steps; borrow rules; should_wait / should_hand_over.
06 budget re-run controller yields to r1 while r1 waits.
07 base_sampling_coord.py: question coordination between the two sampling sites (complement work, completion check).
08-10 sampling controllers/worker changes (region, bucket, subset size, placements, lending/yield rules for slices owned by KL-off runs).
11-12 resolved plans of r1 and r2.

Please look for: correctness bugs (races, wrong conditions, lost progress, double work, deadlocks/thrash between controllers), anything
that could silently change training or sampling semantics (effective batch, precision, data order, sampling keys), unsafe assumptions
in the EP32 change (mesh, KV capacity math, kernel shards), and fail-open vs fail-closed issues. Rank findings by severity with file and
line references and a concrete failure scenario. Do not modify any files.
