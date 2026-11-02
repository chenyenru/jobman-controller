#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/home/rebecca/geo3k-8b-v3-v5p64-20261011
exec 9>"$ROOT/bench.lock"; flock -n 9 || exit 75
export JAX_PLATFORMS=tpu JAX_ENABLE_COMPILATION_CACHE=false PYTHONUNBUFFERED=1
mkdir -p "$ROOT/logs"
exec "$ROOT/venv/bin/python" -u "$ROOT/analysis/gelu-bench/bench_gelu.py" > "$ROOT/logs/bench-gelu-$1.log" 2>&1
