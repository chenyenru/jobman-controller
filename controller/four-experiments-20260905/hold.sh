#!/usr/bin/env bash
set -Eeuo pipefail
: "${TPU_NAME:?}" "${TPU_ZONE:?}" "${BUCKET_MOUNT:?}"
echo "FOUR_EXPERIMENT_CAPACITY_HOLD tpu=$TPU_NAME zone=$TPU_ZONE"
# The experiment controller launches work separately after topology and
# checkpoint preflight. Finishing a workload must not release this TPU.
while true; do sleep 300; done
