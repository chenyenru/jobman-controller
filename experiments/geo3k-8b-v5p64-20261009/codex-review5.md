**Four fixes are resolved; #2 remains incomplete.**

| Finding | Verdict | Evidence and reason |
|---|---|---|
| **#1** Status writes | **Resolved** | [`supervisor.py:12`](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:12) imports `os`; [`:286`](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:286) catches persistence/status-write exceptions. |
| **#3** Probe exceptions | **Resolved** | [`:42`](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:42) isolates host exceptions; observation, diagnosis and absence use it. Checkpoint discovery and completion verification catch exceptions inside their worker loops at lines 104 and 126. |
| **#2** Positive absence | **Not resolved** | [`:224`](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:224) still submits `ABSENT` for cloud `NOT_FOUND`/`PREEMPTED` before checking `positively_alive` at line 232. With incomplete evidence and a live child on another host, repeated cloud responses can fence the claim. **Major:** guard every `ABSENT` branch against positive liveness. The new device probe also has the issue below. |
| **#5** Attempt adoption | **Resolved** | [`:180`](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:180) takes identity/token from Jobman and resets tracking on run-ID change, using only a matching receipt. [`ExternalRuns.rows():89`](/home/rebecca/repo/jobman/jobman/external.py:89) uses `SELECT *`, exposing both `claim_token` and `created_at`, ordered by creation time/run ID. |
| **#8** Completion reconciliation | **Resolved** | [`:169`](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:169) preserves completed lifecycle and reconciles `SUCCEEDED` before the START gate at line 176. Subsequent ticks retain `completed`. |

The [`pgrep` expression](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:133) is correctly quoted: `(worker|entry)` remains ERE alternation, `[t]` prevents matching the probe shell’s literal command, and `[.]` matches a literal dot. Both script names match.

**Confirmed new bugs:**

- **Major — device-probe errors become absence** ([`:134`](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:134)). With no matching device files, Bash passes the literal glob to `fuser`; exit 1 can mean an error, as can a failed `sudo`. Suppressing stderr makes this indistinguishable from verified non-use, so eight `p=1 f=1` responses permit fencing. **Fix:** validate the expected device nodes, preserve diagnostics, and classify lookup/privilege failures as unknown.
- **Minor — transient diagnosis failures permanently lose evidence** ([`:145`](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:145), [`:245`](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:245)). A timed-out log fetch becomes empty stdout; its error is discarded, yet the attempt is marked diagnosed. **Fix:** retain per-host return codes/errors and retry missing diagnostic sections.

**Suspected new bugs:** none additional.

Six existing tests passed. The full preflight stopped at [`test_preflight.py:63`](/home/rebecca/geo3k-8b-v5p64-20261009/test_preflight.py:63) because the read-only sandbox prevents temporary-directory creation. The child-liveness test at line 120 exercises `partial`, not the changed `incomplete` branch. Coverage also omits probe-shell error semantics, checkpoint/completion worker fallback, stale-state adoption with matching receipts, and completion without START.