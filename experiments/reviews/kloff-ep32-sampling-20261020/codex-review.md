Found **3 high and 5 medium issues**. No critical issue confirmed. Training-controller findings apply to both r1 and r2, whose controller sources are identical.

1. **High — Borrowing can take the sibling’s current placement during startup.**  
   [05-kloff_priority.py:65](/home/rebecca/reviews/kloff-ep32-sampling-20261020/05-kloff_priority.py:65), [controller.py:126](/home/rebecca/grpo-gsm8k-20260912/rlzero-beta0-fp32-20261016/controller.py:126).  
   `may_borrow()` permits borrowing whenever the owner has an attempt, without checking whether that attempt occupies the requested slice. During runtime installation or the startup barrier, that slice’s devices can still be idle. The borrower then submits `ABSENT` for the owner’s live claim, potentially fencing it and admitting a competing launch.  
   **Fix:** Pass the target resource/instance identity into the borrowing decision and exclude the owner’s current placement, including staging. Do not reconcile that placement’s claim as stale merely because its devices are idle.

2. **High — A leader can block or evict its sibling from a topology it has disabled.**  
   [05-kloff_priority.py:30](/home/rebecca/reviews/kloff-ep32-sampling-20261020/05-kloff_priority.py:30), [05-kloff_priority.py:73](/home/rebecca/reviews/kloff-ep32-sampling-20261020/05-kloff_priority.py:73).  
   Priority checks use the plan’s accelerator list, while launch selection excludes `disabled_layouts`. If r1 leads but has disabled v6e-64, and v6e-64 is the only available capacity, r2 must wait even though r1 cannot launch there. A running r2 can also be told to hand it over. I reproduced both decisions.  
   **Fix:** Compute priority from currently eligible layouts, including disables, and use the same eligibility predicate for launch and handover.

3. **High — The handover “no new progress” condition can discard completed updates.**  
   [controller.py:151](/home/rebecca/grpo-gsm8k-20260912/rlzero-beta0-fp32-20261016/controller.py:151), [controller.py:301](/home/rebecca/grpo-gsm8k-20260912/rlzero-beta0-fp32-20261016/controller.py:301).  
   `start_step` records the previous high-water mark, not necessarily the restored checkpoint. After observing step 14 and restoring checkpoint 10, newly recomputed step 11 satisfies `step <= start_step`, allowing termination without checkpoint 11. Worse, existing attempts without `start_step` fall back to `last_optimizer_step`, which the preceding code updates to the current step: an uncheckpointed step then qualifies immediately.  
   **Fix:** Record the actual restored baseline; treat missing baselines conservatively. Use a worker-acknowledged checkpoint boundary before stopping to guarantee preservation of completed updates.

4. **Medium — Failed stop commands still release the training placement.**  
   [controller.py:306](/home/rebecca/grpo-gsm8k-20260912/rlzero-beta0-fp32-20261016/controller.py:306).  
   `stop_unit()` returns an exit code, but the caller ignores all results, submits `ABSENT`, and removes the attempt. If SSH or `systemctl stop` returns nonzero, training can continue untracked. A subsequent placement elsewhere can then run concurrently against the same checkpoint root.  
   **Fix:** Retain the attempt until stops succeed and worker absence is confirmed; keep retrying failed stops instead of releasing bookkeeping.

5. **Medium — Cross-site question allocation is not atomic.**  
   [07-base_sampling_coord.py:38](/home/rebecca/reviews/kloff-ep32-sampling-20261020/07-base_sampling_coord.py:38), [helper/controller.py:441](/home/rebecca/gemma4-base-sampling-gsm8k-east5-helper-20261020/controller.py:441).  
   Each controller reads the other’s leases, selects work, and subsequently saves its own assignment under a separate controller lock. When one question remains, both can read it as free and lease it simultaneously. Opposite traversal directions do not prevent this; I reproduced that interleaving. It produces duplicate eight-sample work and duplicate result references.  
   **Fix:** Use a shared allocation lock or transactional lease store covering selection, revalidation, and persisted ownership.

6. **Medium — A dead controller’s question leases never expire or recover.**  
   [07-base_sampling_coord.py:25](/home/rebecca/reviews/kloff-ep32-sampling-20261020/07-base_sampling_coord.py:25).  
   `_leased()` accepts every non-retired assignment without checking freshness. If a controller dies with an assignment and its TPU subsequently disappears, the surviving site excludes that question indefinitely. It can exhaust its queue while `all_covered()` remains false.  
   **Fix:** Track renewable lease ownership and implement recovery that confirms or fences the former worker before reassigning. Expiration alone must not permit concurrent execution.

7. **Medium — Global completion does not produce global results.**  
   [helper/controller.py:318](/home/rebecca/gemma4-base-sampling-gsm8k-east5-helper-20261020/controller.py:318), [helper/controller.py:325](/home/rebecca/gemma4-base-sampling-gsm8k-east5-helper-20261020/controller.py:325).  
   Both controllers aggregate only local references but declare completion using the cross-site union. With, for example, 600 questions in Europe and 519 in east5, both experiments can complete while neither writes the final `result-refs.json` or dataset summary, since those require 1,119 local questions. Published metrics remain partial.  
   **Fix:** Aggregate the validated union of both sites’ local references, deduplicate questions/samples, and write a combined manifest and summary before declaring completion. Regional artifact URIs can remain unchanged.

8. **Medium — Finishing one KL-off run disables lending from the other.**  
   [helper/controller.py:152](/home/rebecca/gemma4-base-sampling-gsm8k-east5-helper-20261020/controller.py:152), [helper/controller.py:163](/home/rebecca/gemma4-base-sampling-gsm8k-east5-helper-20261020/controller.py:163).  
   Lending requires both controllers to have fresh attempts. Once r1 completes and stops refreshing its state, after 600 seconds this condition fails even if r2 is running elsewhere and owns an idle spare slice. The helper yields or refuses that slice for the remainder of r2’s run.  
   **Fix:** Treat explicitly completed runs as having no capacity demand, while retaining conservative handling of stale or unknown nonterminal states.

I’m unsure whether EP32 fits HBM and preserves numerical behavior in actual TPU execution; static checks cannot establish either. This review made no changes or live workload calls.

Checked and found correct:

- All 12 listed review files were read; credential/key files were avoided.
- The five existing layout tests pass. EP32’s training mesh, microbatch arithmetic, and revised KV-group arithmetic are consistent.
- r1/r2 recipe arguments match apart from run/output identities; fp32 state, bf16 compute, and beta-zero checks remain intact.
- Sampling subsets and sampling implementation are byte-identical across sites; manifest/code hashes match, and sampling keys use dataset indices rather than scheduling positions.