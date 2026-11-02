#!/usr/bin/env bash
set -Eeuo pipefail

: "${EXPECTED_TPU_ZONE:?}"
: "${EXPECTED_TPU_PREFIX:?}"
: "${EXPECTED_BUCKET_NAME:?}"
: "${EXPECTED_BUCKET_LOCATION:?}"

test "${TPU_ZONE:?}" = "$EXPECTED_TPU_ZONE"
test "${TPU_WORKER_COUNT:?}" = 1
test "${BUCKET_MOUNT:?}" = /home/rebecca/bucket
mountpoint -q "$BUCKET_MOUNT"
test "$(findmnt -no SOURCE "$BUCKET_MOUNT")" = "$EXPECTED_BUCKET_NAME"
case "${TPU_NAME:?}" in
  "$EXPECTED_TPU_PREFIX"-*|rebecca-jobman-olmo3-v6e8-retry4-east5b-20260826-*) ;;
  *) echo "unexpected TPU name: $TPU_NAME" >&2; exit 2 ;;
esac

echo "V6E8_RETRY_HOLD_READY host=$(hostname) tpu=$TPU_NAME"
while true; do
  echo "V6E8_RETRY_HOLD_HEARTBEAT utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) tpu=$TPU_NAME"
  sleep 300
done
