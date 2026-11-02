#!/bin/bash
# Multi-host Qwen3-VL-8B-Instruct lmms-eval launcher for zhuangl-v5p-64.
#
# A v5p-64 slice requires JAX init quorum from all 8 hosts — single-host
# python -m lmms_eval can't init the TPU backend. This launcher fans out
# to all 8 workers via `gcloud alpha compute tpus tpu-vm ssh --worker=all`,
# mirroring the proven Phase-5 pattern in
# vlm-tpu/scripts/multihost/launch_qwen3vl_grpo_chartqa.sh.
#
# Each host runs its own per-host vLLM engine (TP=4 on local 4 chips,
# TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS=1). They all evaluate the same data
# independently — host 0's run is the canonical output (workers 1-7 burn
# the same compute to satisfy SliceBuilder quorum). For a small smoke
# the 8x waste is irrelevant; for a full sweep we'd partition the data.
#
# Task selection:
#   PROFILE=chart-ocr     (default) chartqa, chartqa_pro, chartmuseum,
#                                   evochart, infovqa_val
#   PROFILE=stem          mmmu_pro_*, mathvision_test, mathvista_testmini
#   PROFILE=knowledge-rec mmstar, realworldqa, simplevqa_en, fvqa, mmvetv2
#   PROFILE=spatial-action cv_bench, embspatial, erqa, game_qa_lite, blink
#   PROFILE=csg           countbenchqa, countqa, tallyqa, mme_realworld_lite,
#                         vstar_bench, aerialvg_bbox, visual_probe_*,
#                         screenspot*, ref_l4_bbox
#   PROFILE=all-zs        union of the five above
#
# Or pass explicit TASKS=foo,bar to override PROFILE.
#
# Tuning knobs (all optional):
#   LIMIT=64       cap per-task examples (smoke)
#   HBM=0.6        lower hbm_utilization if OOM at init
#   MAX_NUM_SEQS=16 real concurrency/vmem knob (continuous batching width)
#   BATCH=8        INERT for vllm_tpu — see note below (kept for CLI parity)
#   TP=4           tensor parallel size (must match local chips per host)

set -euo pipefail

TPU_NAME="${TPU_NAME:-linrong-v5p-32-2}"
ZONE="${ZONE:-us-central1-a}"
TPU_SSH_USER="${TPU_SSH_USER:-rebecca}"
TPU_SSH_TARGET="${TPU_SSH_USER}@${TPU_NAME}"
EVAL_REPO_ROOT="${EVAL_REPO_ROOT:-$HOME/repo/tpu-vero-eval}"
VENV="${VENV:-$HOME/.venvs/qwen3vl-eval}"
VENV_PYTHON="${VENV_PYTHON:-$VENV/bin/python}"

MODEL_PATH="${MODEL_PATH:-$HOME/models/Qwen3-VL-8B-Instruct}"
LMMS_EVAL_HF_TOKENIZER="${LMMS_EVAL_HF_TOKENIZER:-$HOME/bucket/models/Qwen3-8B}"
HF_HOME="${HF_HOME:-$HOME/bucket/hf_cache}"
HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HOME/bucket/eval_datasets_cache}"
PROFILE="${PROFILE:-chart-ocr}"
TP="${TP:-4}"
HBM="${HBM:-0.85}"
# Slice topology (override for non-v5p-64 slices):
#   NUM_HOSTS                = worker hosts in the slice (v5p-64 = 8)
#   CHIPS_PER_PROCESS_BOUNDS = 3D local-chip bounds for SHARDED standalone init
#                              (v5p 4-chip host = "2,2,1"); must multiply to TP.
NUM_HOSTS="${NUM_HOSTS:-8}"
CHIPS_PER_PROCESS_BOUNDS="${CHIPS_PER_PROCESS_BOUNDS:-2,2,1}"
SET_STANDALONE_TOPOLOGY_BOUNDS="${SET_STANDALONE_TOPOLOGY_BOUNDS:-1}"
WORKER_LIST="$(seq -s, 0 $((NUM_HOSTS - 1)))"
# Safe TPU-vmem profile for Qwen3-VL-8B on v5p (proven 2026-05-29 on the
# full chartqa test split = 84.2% relaxed_overall, 2500 examples, no OOM):
#   MAX_NUM_SEQS=16, MAX_NUM_BATCHED_TOKENS=16384.
# The vmem ceiling is set by the ENGINE limits MAX_NUM_SEQS / MAX_NUM_BATCHED_TOKENS
# (they fix the compiled XLA attention/encoder shapes), NOT by BATCH.
# MAX_NUM_SEQS>=64 hits "XLA:TPU compile permanent error. Ran out of memory
# in memory space vmem" mid-run (a wider concurrent batch compiles a bigger
# attention shape than the ~per-chip vmem allows). Don't lower
# MAX_NUM_BATCHED_TOKENS below 16384 — vLLM enforces it >= max per-mm-item
# tokens (16384 = the Qwen3-VL image cap; real ChartQA images are ~510 tok).
#
# BATCH is the lmms-eval --batch_size (per-.chat() micro-batch). As of the
# continuous-batching fix, vllm_tpu.generate_until IGNORES it and submits the
# whole task in one .chat() call so vLLM runs at MAX_NUM_SEQS continuously
# (the old BATCH=8 chunking capped concurrency at 8 and added a ~313x
# tail-latency barrier — that was the ~1.79 s/prompt slowdown). BATCH is kept
# only for CLI parity. To raise throughput, raise MAX_NUM_SEQS (test for vmem
# headroom: 16 -> 24 -> 32). If host RAM is tight on a huge task, cap the
# submission with VLLM_TPU_GEN_CHUNK (e.g. 256) — still continuous-batched.
BATCH="${BATCH:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
SYSTEM_PROMPT="${SYSTEM_PROMPT:-}"
LIMIT="${LIMIT:-}"
# IMG_SIZE: stretch every image to a fixed SxS square so the tpu-inference
# Qwen3-VL vision encoder (jax.jit static on grid_thw) compiles ONCE instead
# of recompiling per unique image resolution (the ChartQA throughput wall).
# Mirrors the RL recipe (ChartQA GRPO uses 512). Unset = native resolution
# (reproduces 0.842). Validate accuracy when enabling.
IMG_SIZE="${IMG_SIZE:-}"
# SHARDED=1: run an INDEPENDENT eval on ALL 8 hosts (each on its own 4 local
# chips, no shared 32-chip mesh / no JAX quorum), each over a disjoint 1/8
# data shard (LMMS_DP_RANK/LMMS_DP_SIZE); results are merged at the end. This
# uses all 32 chips (~8x) instead of host 0 only. Default 0 = legacy mode
# (host 0 evals, workers 1-7 idle to hold the quorum).
SHARDED="${SHARDED:-0}"
# RESUME_SHARDED=1: in SHARDED mode, split the task into smaller logical
# shards. Each worker loops over shard ids, uploads each shard to GCS
# immediately, and writes _SUCCESS last. Retries skip GCS-complete shards.
RESUME_SHARDED="${RESUME_SHARDED:-0}"
RESUME_TOTAL_SHARDS="${RESUME_TOTAL_SHARDS:-}"
RESUME_SHARD_OFFSET="${RESUME_SHARD_OFFSET:-0}"
# Optional exclusive upper bound for a helper slice contributing only part of
# a resumable run. The global LMMS_DP_SIZE remains RESUME_TOTAL_SHARDS.
RESUME_SHARD_STOP="${RESUME_SHARD_STOP:-}"

declare -A PROFILE_TASKS
PROFILE_TASKS[chart-ocr]="chartqa_qwen3vl_zs,chartqa_pro_qwen3vl_zs,chartmuseum_qwen3vl_zs,evochart_qwen3vl_zs,infovqa_val_qwen3vl_zs"
PROFILE_TASKS[stem]="mmmu_pro_standard_qwen3_zs,mmmu_pro_vision_qwen3_zs,mathvision_test_qwen3_zs,mathvista_testmini_qwen3_zs"
PROFILE_TASKS[knowledge-rec]="mmstar_qwen3_zs,realworldqa_qwen3_zs,simplevqa_en_qwen3_zs,fvqa_qwen3_zs,mmvetv2_group_img_qwen3_zs"
PROFILE_TASKS[spatial-action]="cv_bench_qwen3_zs,embspatial_qwen3_zs,erqa_qwen3_zs,game_qa_lite_qwen3_zs,blink_qwen3_zs"
PROFILE_TASKS[csg]="countbenchqa_qwen3vl_zs,countqa_qwen3vl_zs,tallyqa_qwen3vl_zs,mme_realworld_lite_qwen3vl_zs,vstar_bench_qwen3vl_zs,aerialvg_bbox_qwen3vl_zs,visual_probe_easy_qwen3vl_zs,visual_probe_medium_qwen3vl_zs,visual_probe_hard_qwen3vl_zs,screenspot_rec_test_qwen3vl_zs,screenspot_point_in_box_qwen3vl_zs,screenspotpro_point_in_box_qwen3vl_zs,ref_l4_bbox_qwen3vl_zs"
PROFILE_TASKS[all-zs]="${PROFILE_TASKS[chart-ocr]},${PROFILE_TASKS[stem]},${PROFILE_TASKS[knowledge-rec]},${PROFILE_TASKS[spatial-action]},${PROFILE_TASKS[csg]}"

if [[ -n "${TASKS:-}" ]]; then
  TASKS_RESOLVED="$TASKS"
  PROFILE_NAME="explicit"
elif [[ -n "${PROFILE_TASKS[$PROFILE]:-}" ]]; then
  TASKS_RESOLVED="${PROFILE_TASKS[$PROFILE]}"
  PROFILE_NAME="$PROFILE"
else
  echo "[ERROR] Unknown PROFILE='$PROFILE'. Valid: ${!PROFILE_TASKS[*]}" >&2
  exit 1
fi

RUN_TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_NAME="${RUN_NAME:-qwen3vl8b_${PROFILE_NAME}_${RUN_TIMESTAMP}}"
# Workers write to their local disk (gcsfuse bucket is read-only on this slice).
# Results are uploaded to GCS at the end with gcloud storage cp.
LOCAL_OUTPUT="${LOCAL_OUTPUT:-$HOME/lmms_eval/$RUN_NAME}"
GCS_OUTPUT="${GCS_OUTPUT:-gs://rebecca_central1/lmms_eval/$RUN_NAME}"
RESUME_GCS_OUTPUT="${RESUME_GCS_OUTPUT:-$GCS_OUTPUT}"
BUCKET_OUTPUT="$LOCAL_OUTPUT"
JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-gs://rebecca_central1/jax_caches/qwen3vl_eval}"

infer_resume_total_shards() {
  case "$TASKS_RESOLVED" in
    *mmmu_pro_vision*) echo 2048 ;;
    *cv_bench*) echo 128 ;;
    *chartqa*) echo 256 ;;
    *realworldqa*) echo 256 ;;
    *vstar_bench*) echo 64 ;;
    *) echo "$NUM_HOSTS" ;;
  esac
}

if [[ "$RESUME_SHARDED" == "1" ]]; then
  SHARDED=1
  if [[ -z "$RESUME_TOTAL_SHARDS" ]]; then
    RESUME_TOTAL_SHARDS="$(infer_resume_total_shards)"
  fi
  if [[ -z "$RESUME_SHARD_STOP" ]]; then
    RESUME_SHARD_STOP="$RESUME_TOTAL_SHARDS"
  fi
  if (( RESUME_SHARD_STOP <= 0 || RESUME_SHARD_STOP > RESUME_TOTAL_SHARDS )); then
    echo "[ERROR] RESUME_SHARD_STOP must be in 1..$RESUME_TOTAL_SHARDS; got '$RESUME_SHARD_STOP'" >&2
    exit 1
  fi
fi

mkdir -p "$LOCAL_OUTPUT"
LAUNCHER_LOG="$LOCAL_OUTPUT/launcher.log"
# SHARDED mode runs lmms-eval on ALL hosts, so they all need THIS host's code.
# We scp a tarball to each worker's local disk before the fan-out (gcsfuse is
# too stale for fresh cross-host writes — see "gcsfuse cache lies" pitfall).
REMOTE_TARBALL="/tmp/qwen3vl_eval_code_${RUN_NAME//[^A-Za-z0-9_]/_}.tar.gz"

MODEL_ARGS="model=${MODEL_PATH},tensor_parallel_size=${TP},hbm_utilization=${HBM},max_model_len=${MAX_MODEL_LEN},max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS},max_num_seqs=${MAX_NUM_SEQS}"
if [[ -n "$SYSTEM_PROMPT" ]]; then
  MODEL_ARGS="${MODEL_ARGS},system_prompt=${SYSTEM_PROMPT}"
fi
if [[ -n "$IMG_SIZE" ]]; then
  MODEL_ARGS="${MODEL_ARGS},image_fixed_size=${IMG_SIZE}"
fi

sync_hf_auth_to_workers() {
  local auth_files=()
  local auth_tmp=""
  local hf_token_value="${HF_TOKEN:-${HUGGINGFACE_HUB_TOKEN:-}}"

  if [[ -f "$HF_HOME/token" ]]; then
    auth_files+=("$HF_HOME/token")
  fi
  if [[ -f "$HF_HOME/stored_tokens" ]]; then
    auth_files+=("$HF_HOME/stored_tokens")
  fi

  if [[ "${#auth_files[@]}" -eq 0 && -n "$hf_token_value" ]]; then
    auth_tmp="$(mktemp -d /tmp/qwen3vl_hf_auth.XXXXXX)"
    chmod 700 "$auth_tmp"
    printf '%s' "$hf_token_value" > "$auth_tmp/token"
    chmod 600 "$auth_tmp/token"
    auth_files+=("$auth_tmp/token")
  fi

  if [[ "${#auth_files[@]}" -eq 0 ]]; then
    echo "[qwen3vl-eval] WARNING: no Hugging Face auth found in HF_HOME or HF_TOKEN; gated datasets may fail"
    return 0
  fi

  echo "[qwen3vl-eval] syncing Hugging Face auth files to all workers under $HF_HOME"
  local remote_cmd="set -e; mkdir -p '${HF_HOME}'; chmod 700 '${HF_HOME}'"
  gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" \
    --worker=all --zone="$ZONE" --batch-size="$NUM_HOSTS" \
    --command="bash -lc \"${remote_cmd}\"" >/dev/null
  if ! gcloud alpha compute tpus tpu-vm scp "${auth_files[@]}" "$TPU_NAME:$HF_HOME/" \
       --worker=all --zone="$ZONE" >/dev/null; then
    [[ -n "$auth_tmp" ]] && rm -rf "$auth_tmp"
    echo "[qwen3vl-eval] ERROR: failed to sync Hugging Face auth files to workers" >&2
    return 1
  fi
  remote_cmd="chmod 600 '${HF_HOME}/token' '${HF_HOME}/stored_tokens' 2>/dev/null || true"
  gcloud alpha compute tpus tpu-vm ssh "$TPU_NAME" \
    --worker=all --zone="$ZONE" --batch-size="$NUM_HOSTS" \
    --command="bash -lc \"${remote_cmd}\"" >/dev/null
  if [[ -n "$auth_tmp" ]]; then
    rm -rf "$auth_tmp"
  fi
  return 0
}

echo "[qwen3vl-eval] TPU=$TPU_NAME zone=$ZONE ssh=$TPU_SSH_TARGET workers=0..$((NUM_HOSTS - 1)) batch=$BATCH"
echo "[qwen3vl-eval] profile=$PROFILE_NAME tasks=$TASKS_RESOLVED"
echo "[qwen3vl-eval] model=$MODEL_PATH (TP=$TP, HBM=$HBM)"
echo "[qwen3vl-eval] local output = $LOCAL_OUTPUT"
echo "[qwen3vl-eval] GCS upload  = $GCS_OUTPUT"
if [[ "$RESUME_SHARDED" == "1" ]]; then
  echo "[qwen3vl-eval] resume sharded = 1 total_shards=$RESUME_TOTAL_SHARDS source_of_truth=$RESUME_GCS_OUTPUT"
fi
[[ -n "$LIMIT" ]] && echo "[qwen3vl-eval] limit=$LIMIT (per task)"
echo "[qwen3vl-eval] launcher log = $LAUNCHER_LOG"
sync_hf_auth_to_workers 2>&1 | tee -a "$LAUNCHER_LOG"

# Materialize the remote script to a bucket-mounted file so all 8 workers
# can execute it without bash-quoting hell. Two modes (embedded SHARDED flag):
#
#   SHARDED=1 (data-parallel): EVERY host runs an independent lmms-eval on its
#     own 4 local chips, isolated to a single-host TPU slice via
#     TPU_PROCESS_BOUNDS=1,1,1 (no jax.distributed quorum, no shared 32-chip
#     mesh). Each host evaluates a disjoint 1/8 stride of the data
#     (LMMS_DP_RANK=worker-id, LMMS_DP_SIZE=8, WORLD_SIZE=1 so lmms-eval's
#     cross-rank gather never fires) and writes its own results; merged after.
#     This is the eval analogue of the RL rollout's per-host vLLM + data shard.
#
#   SHARDED=0 (legacy): host 0 (-w-0) runs the whole eval; workers 1-7 run a
#     JAX keep-alive stub purely to satisfy SliceBuilder quorum (a v5p-64 won't
#     init the TPU backend single-host without TPU_PROCESS_BOUNDS override).
#     Running 8 *quorum-joined* vLLM engines would break SPMD with
#     "program continuator halted" — which is exactly why SHARDED mode breaks
#     the shared mesh (TPU_PROCESS_BOUNDS=1,1,1) instead of joining it.
#
# Each host writes its log to $LOCAL_OUTPUT/$(hostname)/run.log for live tail.
# Remote script lives in /tmp (not gcsfuse) and is scp'd to each worker below.
REMOTE_SCRIPT="/tmp/qwen3vl_remote_cmd_${RUN_NAME//[^A-Za-z0-9_]/_}.sh"
WORKER_IDLE_SECONDS="${WORKER_IDLE_SECONDS:-14400}"
cat >"$REMOTE_SCRIPT" <<EOF
#!/bin/bash
set -uo pipefail
SHARDED=${SHARDED}
SET_STANDALONE_TOPOLOGY_BOUNDS=${SET_STANDALONE_TOPOLOGY_BOUNDS}
RESUME_SHARDED=${RESUME_SHARDED}
RESUME_TOTAL_SHARDS=${RESUME_TOTAL_SHARDS:-0}
RESUME_SHARD_STOP=${RESUME_SHARD_STOP:-0}
RESUME_SHARD_OFFSET=${RESUME_SHARD_OFFSET}
RESUME_GCS_OUTPUT='${RESUME_GCS_OUTPUT}'
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export TPU_BACKEND_TYPE=jax
export TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS=1
export JAX_PLATFORMS=''
export HF_HOME='${HF_HOME}'
export HF_HUB_CACHE='${HF_HUB_CACHE}'
export HF_DATASETS_CACHE='${HF_DATASETS_CACHE}'
export LMMS_EVAL_HF_TOKENIZER='${LMMS_EVAL_HF_TOKENIZER}'
# NOT setting HF_HUB_OFFLINE=1: datasets.load_dataset calls
# huggingface_hub.dataset_info() for revision resolution even with
# local_files_only=True (fails offline). All hosts have outbound internet;
# the metadata call is small and the parquet is served from the bucket cache.
export HF_HUB_DISABLE_TELEMETRY=1
export JAX_COMPILATION_CACHE_DIR='${JAX_COMPILATION_CACHE_DIR}'

HN="\$(hostname)"
WID="\$(hostname | grep -oE 'w-[0-9]+\$' | grep -oE '[0-9]+\$')"   # worker index = data-shard rank (from the -w-N suffix)
HOUT="${BUCKET_OUTPUT}/\$HN"
RLOG="\$HOUT/run.log"

prepare_output () {
  rm -rf "\$HOUT"
  mkdir -p "\$HOUT"
}

run_eval () {
  cd "${EVAL_REPO_ROOT}"
  ${VENV_PYTHON} -m lmms_eval \\
    --model vllm_tpu \\
    --model_args '${MODEL_ARGS}' \\
    --tasks '${TASKS_RESOLVED}' \\
    --batch_size ${BATCH} \\
    --log_samples \\
    --output_path "\$HOUT" \\
    ${LIMIT:+--limit ${LIMIT}} \\
    >> "\$RLOG" 2>&1
}

sync_eval_code () {
  if [[ -f "${REMOTE_TARBALL}" ]]; then
    mkdir -p "${EVAL_REPO_ROOT}"
    tar xzf "${REMOTE_TARBALL}" -C "${EVAL_REPO_ROOT}" && echo "[\$HN] synced eval code from ${REMOTE_TARBALL}" | tee -a "\$RLOG"
  else
    echo "[\$HN] WARNING: ${REMOTE_TARBALL} missing — running pre-existing local code" | tee -a "\$RLOG"
  fi
}

# Guard against duplicate invocations on the same host: flaky --worker=all batch
# SSH can re-run this command while the first is still holding the TPU chips, so
# the duplicate sees only 1 free chip and dies (tensor_parallel_size=4 > 1). The
# first invocation wins the flock; any duplicate exits 0 before touching output.
exec 9>/tmp/qwen3vl_eval.lock
if ! flock -n 9; then
  echo "[\$HN] another eval already running on this host — skipping duplicate invocation"
  exit 0
fi

if [[ "\$SHARDED" == "1" ]]; then
  if [[ -z "\$WID" ]]; then
    prepare_output
    echo "[\$HN] FATAL: could not parse a worker index from hostname '\$HN' (expected a -w-N suffix); cannot shard." | tee -a "\$RLOG"
    exit 3
  fi
  # Standalone single-host slice (local chips only) — no quorum, no shared mesh.
  if [[ "\$SET_STANDALONE_TOPOLOGY_BOUNDS" == "1" ]]; then
    export TPU_PROCESS_BOUNDS=1,1,1
    export TPU_CHIPS_PER_PROCESS_BOUNDS=${CHIPS_PER_PROCESS_BOUNDS}
  else
    unset TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS TPU_VISIBLE_CHIPS
  fi
  export WORLD_SIZE=1
  if [[ "\$RESUME_SHARDED" == "1" ]]; then
    if [[ "\$RESUME_TOTAL_SHARDS" -le 0 ]]; then
      prepare_output
      echo "[\$HN] FATAL: RESUME_TOTAL_SHARDS must be positive; got '\$RESUME_TOTAL_SHARDS'" | tee -a "\$RLOG"
      exit 4
    fi
    shard_exit=0
    shard_id=\$((WID + RESUME_SHARD_OFFSET))
    while [[ "\$shard_id" -lt "\$RESUME_SHARD_STOP" ]]; do
      shard_label="\$(printf 'shard-%04d' "\$shard_id")"
      HOUT="${BUCKET_OUTPUT}/\$shard_label"
      RLOG="\$HOUT/run.log"
      GCS_SHARD_OUTPUT="\$RESUME_GCS_OUTPUT/\$shard_label"

      if gcloud storage ls "\$GCS_SHARD_OUTPUT/_SUCCESS" >/dev/null 2>&1; then
        echo "[\$HN] SKIP \$shard_label: found \$GCS_SHARD_OUTPUT/_SUCCESS"
        shard_id=\$((shard_id + ${NUM_HOSTS}))
        continue
      fi

      prepare_output
      sync_eval_code
      export LMMS_DP_RANK="\$shard_id"
      export LMMS_DP_SIZE="\$RESUME_TOTAL_SHARDS"
      echo "[\$HN] RESUME SHARD \$shard_id/\$RESUME_TOTAL_SHARDS — independent eval on local ${TP} chips; log=\$RLOG" | tee -a "\$RLOG"
      attempt_marker="\$HOUT/.attempt_started"
      touch "\$attempt_marker"
      run_eval
      exit_code=\$?
      echo "[\$HN] RESUME SHARD \$shard_id exit=\${exit_code}; output=\$HOUT" | tee -a "\$RLOG"
      tail -20 "\$RLOG"
      if [[ "\$exit_code" -ne 0 ]]; then
        shard_exit="\$exit_code"
        break
      fi
      result_file="\$(find "\$HOUT" -maxdepth 1 -type f -name '*_results.json' -newer "\$attempt_marker" -print -quit)"
      samples_file="\$(find "\$HOUT" -maxdepth 1 -type f -name '*_samples_*.jsonl' -newer "\$attempt_marker" -print -quit)"
      if [[ -z "\$result_file" || -z "\$samples_file" || ! -s "\$samples_file" ]]; then
        echo "[\$HN] ERROR: shard produced no fresh results/samples artifacts; refusing _SUCCESS" | tee -a "\$RLOG"
        shard_exit=7
        break
      fi

      upload_ok=0
      for upload_attempt in 1 2 3; do
        if gcloud storage cp --recursive "\$HOUT" "\$(dirname "\$GCS_SHARD_OUTPUT")/" >> "\$RLOG" 2>&1; then
          upload_ok=1
          break
        fi
        echo "[\$HN] WARN: shard upload attempt \$upload_attempt/3 failed" | tee -a "\$RLOG"
        sleep \$((upload_attempt * 5))
      done
      if [[ "\$upload_ok" -ne 1 ]]; then
        echo "[\$HN] ERROR: failed to upload \$shard_label to \$GCS_SHARD_OUTPUT" | tee -a "\$RLOG"
        tail -40 "\$RLOG"
        shard_exit=5
        break
      fi
      touch "\$HOUT/_SUCCESS"
      if ! gcloud storage cp "\$HOUT/_SUCCESS" "\$GCS_SHARD_OUTPUT/_SUCCESS" >> "\$RLOG" 2>&1; then
        echo "[\$HN] ERROR: failed to upload \$shard_label _SUCCESS marker" | tee -a "\$RLOG"
        shard_exit=6
        break
      fi
      echo "[\$HN] COMPLETE \$shard_label uploaded to \$GCS_SHARD_OUTPUT with _SUCCESS" | tee -a "\$RLOG"
      shard_id=\$((shard_id + ${NUM_HOSTS}))
    done
    exit "\$shard_exit"
  fi

  export LMMS_DP_RANK=\$WID
  export LMMS_DP_SIZE=${NUM_HOSTS}
  prepare_output
  echo "[\$HN] SHARD \$WID/${NUM_HOSTS} — independent eval on local ${TP} chips; log=\$RLOG" | tee -a "\$RLOG"
  # Sync this run's eval code (scp'd to local disk by the launcher) so every
  # host runs the SAME code (editable install picks up the updated .py files).
  sync_eval_code
  run_eval
  exit_code=\$?
  echo "[\$HN] SHARD \$WID exit=\${exit_code}; output=\$HOUT" | tee -a "\$RLOG"
  tail -20 "\$RLOG"
  exit \${exit_code}
else
  export TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1
  prepare_output
  if [[ "\$HN" == *-w-0 ]]; then
    echo "[\$HN] HOST 0 — running lmms-eval; log= \$RLOG output=\$HOUT" | tee -a "\$RLOG"
    run_eval
    exit_code=\$?
    echo "[\$HN] HOST 0 exit=\${exit_code}; log= \$RLOG output=\$HOUT" | tee -a "\$RLOG"
    tail -30 "\$RLOG"
    exit \${exit_code}
  else
    echo "[\$HN] WORKER — keeping JAX SliceBuilder alive for ${WORKER_IDLE_SECONDS}s" | tee -a "\$RLOG"
    ${VENV_PYTHON} -u -c "
import os, time, jax
print(f'[\$HN] jax.devices()={len(jax.devices())} local={len(jax.local_devices())} pid={os.getpid()}', flush=True)
time.sleep(${WORKER_IDLE_SECONDS})
" >> "\$RLOG" 2>&1
    echo "[\$HN] WORKER stub exit=\$?" | tee -a "\$RLOG"
    exit 0
  fi
fi
EOF
chmod +x "$REMOTE_SCRIPT"

# scp the remote script to all workers (bucket is read-only; can't write via gcsfuse)
echo "[qwen3vl-eval] distributing remote_cmd.sh to all $NUM_HOSTS workers"
if ! gcloud alpha compute tpus tpu-vm scp "$REMOTE_SCRIPT" "$TPU_SSH_TARGET:$REMOTE_SCRIPT" \
     --worker=all --zone="$ZONE" 2>&1 | tee -a "$LAUNCHER_LOG"; then
  echo "[qwen3vl-eval] ERROR: failed to scp remote_cmd.sh to workers" >&2; exit 1
fi

# SHARDED: package this host's eval code and scp it to every host's local disk
# so all 8 run identical code (workers otherwise have whatever they last pulled).
if [[ "$SHARDED" == "1" ]]; then
  LOCAL_TARBALL="$(mktemp /tmp/qwen3vl_eval_code.XXXXXX.tar.gz)"
  echo "[qwen3vl-eval] SHARDED: packaging eval code (lmms_eval, tools) for all hosts"
  tar czf "$LOCAL_TARBALL" -C "$EVAL_REPO_ROOT" lmms_eval tools
  if gcloud alpha compute tpus tpu-vm scp "$LOCAL_TARBALL" "$TPU_SSH_TARGET:$REMOTE_TARBALL" \
       --worker=all --zone="$ZONE" >/dev/null 2>&1; then
    echo "[qwen3vl-eval] code synced to all hosts -> $REMOTE_TARBALL"
  else
    echo "[qwen3vl-eval] ERROR: code scp to workers failed — aborting (would run stale code)" >&2
    rm -f "$LOCAL_TARBALL"; exit 1
  fi
  rm -f "$LOCAL_TARBALL"
fi

echo "[qwen3vl-eval] fanning out to all $NUM_HOSTS workers"
echo "[qwen3vl-eval] tail per-host with (on each worker's local disk):"
if [[ "$RESUME_SHARDED" == "1" ]]; then
  echo "  tail -f $LOCAL_OUTPUT/shard-0000/run.log"
else
  echo "  tail -f $LOCAL_OUTPUT/<hostname>/run.log"
fi
# gcloud will report non-zero because worker stubs always exit non-zero
# (SIGTERM'd by ssh teardown). Disable set -e / pipefail around the call
# so the script reaches the post-fan-out metric check.
set +e
set +o pipefail
gcloud alpha compute tpus tpu-vm ssh "$TPU_SSH_TARGET" --zone="$ZONE" \
  --worker="$WORKER_LIST" --batch-size="$NUM_HOSTS" \
  --command="bash ${REMOTE_SCRIPT}" \
  2>&1 | tee -a "$LAUNCHER_LOG"
FAN_EXIT=$?
set -e
set -o pipefail
echo "[qwen3vl-eval] fan-out raw exit=$FAN_EXIT (workers always SIGTERM at end — see below for real status)"

# Collect results from workers onto the controller's local disk.
# Workers wrote to $LOCAL_OUTPUT/<hostname>/ on their own local disks;
# scp them back here so the metric check and GCS upload work from one place.
if [[ "$SHARDED" == "1" && "$RESUME_SHARDED" != "1" ]]; then
  echo "[qwen3vl-eval] SHARDED: collecting per-host results from all $NUM_HOSTS workers"
  COLLECT_TMP="$(mktemp -d /tmp/qwen3vl_eval_collect.XXXXXX)"
  for w in $(seq 0 $((NUM_HOSTS - 1))); do
    WORKER_TMP="$COLLECT_TMP/worker-$w"
    mkdir -p "$WORKER_TMP"
    if gcloud alpha compute tpus tpu-vm scp "$TPU_SSH_TARGET:$LOCAL_OUTPUT/" "$WORKER_TMP/" \
         --worker="$w" --zone="$ZONE" --recurse 2>/dev/null; then
      rsync -a "$WORKER_TMP/$(basename "$LOCAL_OUTPUT")/" "$LOCAL_OUTPUT/" 2>/dev/null || \
        rsync -a "$WORKER_TMP/" "$LOCAL_OUTPUT/"
    else
      echo "[qwen3vl-eval] WARNING: scp from worker $w failed (may be ok if no results)"
    fi
  done
  rm -rf "$COLLECT_TMP"
elif [[ "$SHARDED" != "1" ]]; then
  echo "[qwen3vl-eval] collecting host-0 results"
  COLLECT_TMP="$(mktemp -d /tmp/qwen3vl_eval_collect.XXXXXX)"
  if gcloud alpha compute tpus tpu-vm scp "$TPU_SSH_TARGET:$LOCAL_OUTPUT/" "$COLLECT_TMP/" \
       --worker=0 --zone="$ZONE" --recurse 2>/dev/null; then
    rsync -a "$COLLECT_TMP/$(basename "$LOCAL_OUTPUT")/" "$LOCAL_OUTPUT/" 2>/dev/null || \
      rsync -a "$COLLECT_TMP/" "$LOCAL_OUTPUT/"
  else
    echo "[qwen3vl-eval] WARNING: scp from worker 0 failed"
  fi
  rm -rf "$COLLECT_TMP"
else
  echo "[qwen3vl-eval] RESUME_SHARDED: skipping scp collection; syncing completed shards from GCS below"
fi

if [[ "$SHARDED" == "1" ]]; then
  if [[ "$RESUME_SHARDED" == "1" ]]; then
    echo "[qwen3vl-eval] RESUME_SHARDED: syncing successful shards from $RESUME_GCS_OUTPUT to $LOCAL_OUTPUT"
    mkdir -p "$LOCAL_OUTPUT"
    find "$LOCAL_OUTPUT" -mindepth 1 -maxdepth 1 -type d -name 'shard-[0-9][0-9][0-9][0-9]' -exec rm -rf {} +
    rm -f "$LOCAL_OUTPUT/merged_results.json" "$LOCAL_OUTPUT/merged_results.json.tmp"
    if ! gcloud storage rsync -r "$RESUME_GCS_OUTPUT" "$LOCAL_OUTPUT" 2>&1 | tee -a "$LAUNCHER_LOG"; then
      echo "[qwen3vl-eval] ERROR: failed to sync resumable shards from GCS" | tee -a "$LAUNCHER_LOG"
      REAL_EXIT=1
    else
      while IFS= read -r shard_dir; do
        shard_id="${shard_dir##*-}"
        if (( 10#$shard_id >= RESUME_TOTAL_SHARDS )); then
          rm -rf "$shard_dir"
        fi
      done < <(find "$LOCAL_OUTPUT" -mindepth 1 -maxdepth 1 -type d -name 'shard-[0-9][0-9][0-9][0-9]')
      success_count="$(find "$LOCAL_OUTPUT" -mindepth 2 -maxdepth 2 -name _SUCCESS | wc -l | tr -d ' ')"
      echo "[qwen3vl-eval] RESUME_SHARDED: found $success_count/$RESUME_TOTAL_SHARDS successful shards"
      if [[ "$success_count" -ne "$RESUME_TOTAL_SHARDS" ]]; then
        echo "[qwen3vl-eval] RESUME_SHARDED: incomplete shard set; skipping merge until all _SUCCESS markers exist"
        REAL_EXIT=1
      else
        REAL_EXIT=0
      fi
    fi
  else
    REAL_EXIT=0
  fi

  # Data-parallel: each host wrote its own shard's results. Success = the
  # merge over all per-host samples.jsonl yields global metrics.
  if [[ "$REAL_EXIT" -eq 0 ]]; then
    echo "[qwen3vl-eval] SHARDED: merging shard results into global metrics..."
    set +e
    "$VENV_PYTHON" "${EVAL_REPO_ROOT}/tools/merge_shards.py" "$LOCAL_OUTPUT" 2>&1 | tee -a "$LAUNCHER_LOG"
    REAL_EXIT=${PIPESTATUS[0]}
    set -e
  fi
  if [[ "$REAL_EXIT" -ne 0 ]]; then
    echo "[qwen3vl-eval] merge failed / no shard results — per-host error tails:"
    for d in "$LOCAL_OUTPUT"/*/; do
      [[ -f "$d/run.log" ]] || continue
      echo "  --- $d run.log ---"
      grep -E "Error during evaluation|RESOURCE_EXHAUSTED|Traceback|DEADLINE_EXCEEDED|SliceBuilder" "$d/run.log" 2>/dev/null | tail -3 || true
    done
  elif grep -R -q -E "Error during evaluation|Traceback|RESOURCE_EXHAUSTED|DEADLINE_EXCEEDED|SliceBuilder" "$LOCAL_OUTPUT"/*/run.log 2>/dev/null; then
    echo "[qwen3vl-eval] shard logs contain evaluation errors — treating run as failed:"
    for d in "$LOCAL_OUTPUT"/*/; do
      [[ -f "$d/run.log" ]] || continue
      echo "  --- $d run.log ---"
      grep -E "Error during evaluation|RESOURCE_EXHAUSTED|Traceback|DEADLINE_EXCEEDED|SliceBuilder" "$d/run.log" 2>/dev/null | tail -3 || true
    done
    REAL_EXIT=1
  fi
else
  # Legacy: workers 1-7 exit non-zero (their sleep stub is SIGTERM'd at ssh
  # teardown), so success is determined by host 0 only. lmms-eval swallows
  # exceptions and exits 0, so the metric table appearing is the real signal.
  HOST0_LOG="$(ls "$LOCAL_OUTPUT"/*-w-0/run.log 2>/dev/null | head -1 || true)"
  if [[ -n "$HOST0_LOG" ]] && [[ -f "$HOST0_LOG" ]] && grep -q "^|.*relaxed_overall\|^|.*Tasks.*Metric" "$HOST0_LOG"; then
    echo "[qwen3vl-eval] HOST 0 produced metrics — eval succeeded."
    REAL_EXIT=0
  else
    echo "[qwen3vl-eval] HOST 0 did NOT produce metrics. Check $HOST0_LOG for 'Error during evaluation'."
    grep -E "Error during evaluation|ValueError|RESOURCE_EXHAUSTED|RuntimeError" "$HOST0_LOG" 2>/dev/null | tail -3 || true
    REAL_EXIT=1
  fi
fi

echo "[qwen3vl-eval] artifacts under $LOCAL_OUTPUT:"
find "$LOCAL_OUTPUT" -maxdepth 4 -type f -printf "%P  (%s bytes)\n" 2>&1 | head -40 || true

if [[ "$SHARDED" != "1" ]] && [[ -n "${HOST0_LOG:-}" ]] && [[ -f "${HOST0_LOG:-}" ]] && [[ "$REAL_EXIT" -eq 0 ]]; then
  echo ""
  echo "[qwen3vl-eval] ── accuracy table from host 0 ──────────────────────"
  awk '/^\|\s*Tasks\s*\|/{p=1} p' "$HOST0_LOG" | head -20 || true
fi

# Upload results to GCS
echo "[qwen3vl-eval] uploading results to $GCS_OUTPUT"
if gcloud storage cp --recursive "$LOCAL_OUTPUT" "$(dirname "$GCS_OUTPUT")/" 2>&1 | tee -a "$LAUNCHER_LOG"; then
  echo "[qwen3vl-eval] uploaded -> $GCS_OUTPUT"
else
  echo "[qwen3vl-eval] WARNING: GCS upload failed; results are still at $LOCAL_OUTPUT"
fi

exit $REAL_EXIT
