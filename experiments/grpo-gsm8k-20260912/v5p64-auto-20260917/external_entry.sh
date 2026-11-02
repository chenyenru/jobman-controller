#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

readonly root=/home/rebecca/grpo-gsm8k-20260912/v5p64-auto-20260917
readonly revision=cc79eb8b0172849875f9dd767946113dc9c40d28
readonly source_root="$root/maxtext-$revision"
readonly expected_tpu=${1:?expected TPU name}
readonly config_name=${2:?config name}
readonly smoke_run=${3:?smoke run name}
readonly smoke_output=${4:?smoke output URI}
readonly expected_workers=${5:-16}
readonly expected_queue=${6:-suspended-refresh-east5a-v5p128-x2-20260905-r1}
readonly expected_local_devices=${7:-4}
readonly production_run_name=${8:-}
readonly production_output=${9:-}

test "${TPU_NAME:?}" = "$expected_tpu"
test -n "${TPU_ZONE:?}"
test "${TPU_WORKER_COUNT:?}" = "$expected_workers"
test "${JOBMAN_QUEUE_NAME:?}" = "$expected_queue"
test "${BUCKET_MOUNT:?}" = /home/rebecca/bucket
test -s "$root/maxtext-${revision}.tar.gz"
test -s "$root/tpu_inference-0.0.0.post2.tar.gz"
test -s "$root/run_nonpathways.sh"
test -s "$root/runtime_patch.py"
test -s "$root/tracked_entry.py"
test -s "$HOME/.netrc"
if ! test -s "$source_root/.grpo-source-revision"; then
  mkdir -p "$source_root"
  tar -xzf "$root/maxtext-${revision}.tar.gz" -C "$source_root"
  printf '%s\n' "$revision" > "$source_root/.grpo-source-revision"
fi
test "$(<"$source_root/.grpo-source-revision")" = "$revision"
case "$config_name" in
  rl_gsm8k_qwen3_5_35b_a3b_*)
    test -s "$root/qwen-assets.tar.gz"
    if ! test -s "$root/assets/qwen35/tokenizer.json"; then
      mkdir -p "$root/assets/qwen35"
      tar -xzf "$root/qwen-assets.tar.gz" -C "$root"
    fi
    test -s "$root/.hf-token"
    test -s "$root/assets/qwen35/tokenizer.json"
    ;;
  rl_gsm8k_gemma4_26b_a4b_*)
    test -s /home/rebecca/gemma4-26b-gsm8k-20260911/model-assets/tokenizer.json
    ;;
  *) exit 64 ;;
esac
cd "$source_root"
exec bash "$root/run_nonpathways.sh" "$config_name" "$smoke_run" "$smoke_output" \
  "$TPU_ZONE" "$expected_workers" "$expected_local_devices" \
  "$production_run_name" "$production_output"
