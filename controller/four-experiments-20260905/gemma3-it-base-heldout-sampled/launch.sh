#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/rebecca/gemma3-it-base-heldout-sampled-k1-dcc83ea8
exec 9>launch.lock
flock -n 9 || exit 75
test ! -f output/metrics.json || exit 0
case "$(findmnt -T . -n -o FSTYPE)" in ext4|xfs|btrfs) ;; *) exit 74;; esac
shopt -s nullglob
devices=(/dev/vfio/[0-9]*)
test "${#devices[@]}" = 8
if sudo -n fuser "${devices[@]}" >/dev/null 2>&1; then exit 75; else test "$?" = 1; fi
export ENABLE_DISTRIBUTED_INIT=0 JAX_PLATFORMS=tpu TOKENIZERS_PARALLELISM=false
unset TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS TPU_VISIBLE_CHIPS
export HF_HOME=/home/rebecca/.cache/huggingface
trap 'echo FAILED > status' ERR
echo RUNNING > status
/home/rebecca/.venvs/posttraining8k-sft/bin/python -u run.py
echo SUCCEEDED > status
