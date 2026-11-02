# Storage cuts — 2026-10-25 (user-approved: "Old whole checkpoints, RLVR keep latest 2, OpenR1 SFT old steps")

Context: 10-23 bill $8.93; east5 regrew to ~7.96 TB (RLVR C started, OpenR1 SFT finished with 10 ckpts) → ~$10/day trajectory.
The 10-23 record folder (storage-cleanup-20261023/) and storage-cleanup-20261016/ were found deleted on 10-25 (not by this session).

| What | GiB | Manifest / log |
|------|-----|----------------|
| RL-Zero r1 step 230, r2 step 35, euw4 v5pstep2 run, DeepScaleR 50/100/150×2/188 | 850.1 | old-manifest.jsonl, old-rm.log |
| OpenR1 SFT trainer folders 1872/2106/3822 (opt 936/1053/1911; run COMPLETED at 1955). 2496 = pinned opt 1248, KEPT | 345.6 | sft-manifest.jsonl, sft-rm.log; logged in the run's checkpoint-deletions.jsonl |
| RLVR A step 115, C step 13 (latest 2) — applied by hand: units stopped 23:05 UTC, Jobman PAUSED (not by this session) | 509.5 | latest2-manifest.jsonl; run state deleted_at + checkpoint-deletions.jsonl |
| **Total** | **~1,705** | ≈ $1.12/day |

Controller change (A/B/C via make_plans.py; backups *.before-latest2): policy LATEST2_EVERY50_VERIFIED_PINNED, keep_latest=2,
retention also applied when a run has no attempt (pending/held/blocked). Tests: the ctl fixture now blocks the real GCS client
(two scratch test runs had reached the real bucket and tried run A step 307, which does not exist: 0 bytes removed).

## Later 2026-10-25: OpenR1 SFT pinned checkpoints → weights only (user: "strip optimizer states from the finished SFT's pinned checkpoints")
Folders 156/312/624/1248/2496 (opt 78/156/312/624/1248): optimizer_state/ deleted, 392.1 GiB / 1,115 objects
(sftopt-manifest.jsonl, sftopt-rm.log; logged in the run's checkpoint-deletions.jsonl). model_params (36.7 GiB each) and
metadata kept; the eval manifest-v1 reads only model_params. Final 3910 and 3900 untouched. Running total ≈ 2,097 GiB ≈ $1.38/day.

## 2026-10-26: pt98k SFT (COMPLETED) → weights only (user: "Strip pt98k SFT optimizer")
r1 824/1030/1236 and regen309 206/412/618: optimizer_state/ deleted, 469.4 GiB / 1,338 objects (pt98ksft-manifest.jsonl,
pt98ksft-rm.log; logged in each run dir's checkpoint-deletions.jsonl). model_params (36.7 GiB each) kept.
10-24 bill was $10.05 (pre-cut, checkpoint-write Class A $0.45); 10-25 expected ~$10 (east5 ~7.96 TB most of the day).
Measured 10-26 17:40 UTC by listing: east5 6,207, central1 631, euw4 201, tokyo 63 GiB (before this strip).
Quiet-day projection after this strip: ~$8.5/day; RLVR A/B/C paused (resuming regrows ~1 ckpt of 254 GiB per run).

## 2026-10-26 batch 3 (user: "1. Approved rules now, 2. Finished-run leftovers, 4. Strip r2 optimizer")
981.3 GiB / 2,888 objects (batch3-manifest.jsonl, batch3-rm.log; one object was already gone, 404).
- RLVR A step 116 deleted (latest 2; 117/118 + verified 109/112 kept); B step 100 optimizer stripped (weights-only milestone).
  Controller states updated (deleted_at / weights_only_at) while units were stopped.
- OpenR1 SFT 3900 deleted, 3910 optimizer stripped (weights kept). Qwen3.5 GSM8K GRPO 214/215/232 deleted (233 kept).
  Qwen3.5 cot6144 SFT 160/320/466 optimizer stripped.
- RL-Zero r2 step 40 optimizer stripped: r2 can only restart, not resume (RESUME-NOT-POSSIBLE.md in its run dir).
Not applied: group 3 (unreferenced old weights), RLVR keep-1-verified.
east5 after: ~4,757 GiB.

## 2026-10-26: RLVR A/B/C CANCELLED (user: "cancel RLVR A, B, and C runs" → "Keep final weights only")
Deleted 2,815.9 GiB / 7,510 objects (abc-manifest.jsonl, abc-rm.log, 0 errors): A 109/112/117 + 118 optimizer,
B 92/98/102 + 104 optimizer, C 9/10/14 + 15 optimizer. Kept (weights only, ~580 GiB): A 50/100/118, B 50/100/104, C 15.
Runs cannot be resumed. east5 after: ~1,940 GiB.
