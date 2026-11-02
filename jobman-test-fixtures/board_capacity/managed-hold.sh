#!/usr/bin/env bash
set -Eeuo pipefail

: "${EXPECTED_TPU_ZONE:?}"
: "${EXPECTED_TPU_PREFIX:?}"
: "${EXPECTED_TPU_INDEX_START:?}"
: "${EXPECTED_TPU_INDEX_END:?}"
: "${EXPECTED_WORKER_COUNT:?}"
: "${EXPECTED_BUCKET_NAME:?}"
: "${EXPECTED_BUCKET_LOCATION:?}"

test "${TPU_ZONE:?}" = "$EXPECTED_TPU_ZONE"
test "${TPU_WORKER_COUNT:?}" = "$EXPECTED_WORKER_COUNT"
test "${BUCKET_MOUNT:?}" = /home/rebecca/bucket
mountpoint -q "$BUCKET_MOUNT"
test "$(findmnt -no SOURCE "$BUCKET_MOUNT")" = "$EXPECTED_BUCKET_NAME"

bucket_location=$(gcloud storage buckets describe "gs://$EXPECTED_BUCKET_NAME" \
  --format='value(location)')
test "${bucket_location^^}" = "$EXPECTED_BUCKET_LOCATION"

case "${TPU_NAME:?}" in
  "$EXPECTED_TPU_PREFIX"-*) ;;
  *) echo "unexpected TPU name: $TPU_NAME" >&2; exit 2 ;;
esac
tpu_index=${TPU_NAME##*-}
test "$tpu_index" -ge "$EXPECTED_TPU_INDEX_START"
test "$tpu_index" -le "$EXPECTED_TPU_INDEX_END"

echo "MANAGED_CAPACITY_HOLD_READY host=$(hostname) tpu=$TPU_NAME zone=$TPU_ZONE"
while true; do
  echo "MANAGED_CAPACITY_HOLD_HEARTBEAT utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) tpu=$TPU_NAME"
  sleep 300
done
