# Live launch repair, 2026-09-07

User asked to make sure workloads run, including SSH diagnosis.

## Europe

The first Europe controller actually started preparation on all eight workers.
Worker0 SSH verified completed package installation, asset/CPU checks, full7B
sharding-shape contract and26 full-mixture tests. Distributed baseline then
failed before any optimizer update: TPU mmap returned EAGAIN.

Worker0 has about700GiB available RAM and no reported device owner after the
failure. SSH locked-memory limit is unlimited, but systemd's default locked
memory limit is8MiB. Both validation and production controller launchers now
explicitly set `LimitMEMLOCK=infinity`, keeping `LimitNOFILE=1048576` and
running the workload as rebecca.26 controller tests passed.

Europe plan now references the r3-memlock launcher artifact. Existing r2
source/config and prepared bootstrap roots are preserved. Fresh all-host
ownership checks and full-state hardware validation remain mandatory. An
applied assignment or running installer is not production optimizer progress.

## v5p

Our read-only worker0 check found a completed old bootstrap, not a hung
installer.70GiB free is below the80GiB fresh-install floor. Disposable caches
are only0.85GiB. Verified same-filesystem model/tokenizer hardlink reuse was
implemented and tested (23 tests), preserving source assets and fetching the
9.8k dataset afresh; no optimizer state or validation receipts are reused.

The user-owned task `Check v5p128 training status` is concurrently updating
the v5p plan and r2 artifacts. Preserve its work. This task did not replace
that plan when the expected old content differed. Our r2-local-reuse capsule
is unused. The other task must bind a launcher with the memory-lock fix before
claiming production is runnable; old immutable launchers remain unchanged.

## Other workloads and authentication

OLMoSFT exact TPU SSH returns NOT_FOUND. Its durable full-state step30 HF
checkpoint was verified by the existing recovery verifier at commit
`d702f3adeea2f4e3323c5188dd30a909fbacba34`. No matching East5v6e32 with a
RUNNING hold was recorded, so no step-zero restart or duplicate was issued.
Geo3K intended refresh-extra v6e8-r1-2 is NOT_FOUND/provisioning.

gcloud's active account selection was empty while its default controller
service-account credentials remained valid. Verified that identity through
metadata and a successful explicit-account read-only TPU describe; restored
the same account selection. No credentials were created, replaced or printed.
