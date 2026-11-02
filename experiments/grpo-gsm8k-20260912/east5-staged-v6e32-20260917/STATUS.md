# Pending v6e-32 staged smoke

User retargeted to `rebecca-jobman-us-east5-v6e32-five-2026-r3936c14d3f72f134ffef`, resource `us-east5-v6e32-five-20260914:1`, generation 4, us-east5-b. No claim or worker launch has occurred.

At 00:16 UTC the TPU reported READY / UNHEALTHY_MAINTENANCE; subsequent exact cloud reads returned HTTP 404 (resource not found). The pending recipe, observer scope and manifest have been retargeted and validated. Timer gemma-east5-staged-v6e32.timer retries every three minutes, with launch enabled only after matching slot/configuration, healthy TPU, exclusive ownership, eight idle workers, and regional checkpoint validation. Bounded deadline: 2026-09-17T02:18:35.988068+00:00.

Europe v6e-8 run was not changed. Protocol: [protocol.json](protocol.json).
