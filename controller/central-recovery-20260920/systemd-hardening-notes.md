# Experiment service lifecycle protection

Applied to the launchers listed in systemd-hardening-files.json. Transient units use --collect; fixed-name launchers clear failed state without stopping live services. Systemd atomically rejects duplicate active unit names. Existing Jobman claims, launch locks, device checks and retry limits remain in place.

Persistent Qwen3-VL monitor services are started using systemctl start, not recreated with systemd-run. Central ensure preserves active/activating/reloading/deactivating services, and resets failed state before starting an eligible failed service. DeepScaleR reports observation/launch errors separately from idle-capacity shortage.

Diagnostics remain in existing persistent workload logs, status files and the journal. No global reset-failed or trainer stop was performed. Historical snapshot copies were left unchanged. New independent launchers must adopt the same lifecycle policy; this is not an OS-wide override.

Validation: 11 central lifecycle/decision tests; 14 DeepScaleR adapter tests; Python and embedded remote-code parse checks; actual harmless transient failure followed by successful immediate reuse of the same service name.

Deployment: reloaded central, Gemma v6e16/v5p64 and Qwen idle-continuation supervisors. Evaluation remote agents are read from disk and transferred at placement. Other recovery scripts read updated launchers on invocation. Paused historical controllers remain paused.
