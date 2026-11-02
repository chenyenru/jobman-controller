**The evidence-loss finding is resolved. One minor, nonblocking issue remains.**

- **Call volume:** [supervisor.py:151](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:151) still invokes `safe_parallel()`, which fetches all eight hosts. `missing` limits which results are saved, not which hosts are contacted. A retry missing only host 5 therefore makes seven unnecessary fetches. The test mocks `safe_parallel`, so it misses this.
- **Retention and reporting are correct:** saved tails survive retries; stale `.fetch-error` files remain on disk but disappear from the combined report and extracted signals after success. Directory creation supports repeated calls, and completion requires all eight logs.
- **Exited-path handling is correct:** `diagnosed` is updated only on completion; `failure_reported` deduplicates events; failure counting remains idempotent.

I found **no additional blocker to starting outside the accepted limitations** in this scoped review.

Four preflight checks passed before the sandbox blocked temporary-directory creation. In-memory checks passed for retention and exited-path handling and confirmed the call-volume issue. No files were modified, protected files opened, or operational/network commands executed.