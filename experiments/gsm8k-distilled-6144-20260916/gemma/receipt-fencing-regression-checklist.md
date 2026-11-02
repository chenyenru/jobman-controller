# Receipt collection regression checklist

- Reject changed physical node before SSH.
- Recheck exclusive claim, shard fence, node and trust after SSH.
- Reject bounded transport failure before ingestion.
- Reject corrupt or incomplete durable manifests.
- Preserve checkpoint progress and original evidence timestamps.

12 local checks passed; live TPU receipt capture remains unverified.
