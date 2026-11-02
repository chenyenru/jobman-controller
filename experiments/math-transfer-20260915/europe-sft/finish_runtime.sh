#!/usr/bin/env bash
set -euo pipefail
R=/home/rebecca/math-transfer-20260915
P=/home/rebecca/qwen35-gsm8k-eval-20260911/.venv/bin/python
/home/rebecca/.local/bin/uv pip install --python "$P" -c "$R/runtime-constraints.txt" qwix==0.1.8
/home/rebecca/.local/bin/uv pip install --python "$P" --no-deps "google-jetstream@https://github.com/AI-Hypercomputer/JetStream/archive/29329e8e73820993f77cfc8efe34eb2a73f5de98.zip"
"$P" -c 'from maxtext import pyconfig; from maxtext.inference.offline_engine import OfflineEngine; print("Runtime import validation passed")'
printf '{"phase":"RUNTIME_PREPARED"}\n' > "$R/runtime-ready.json"
