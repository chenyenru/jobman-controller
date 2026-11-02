#!/usr/bin/env bash
set -euo pipefail
umask 077
R=/home/rebecca/math-autostart-20260915/gemma/worker
T=/home/rebecca/math-autostart-20260915/gemma/runtime
U=/home/rebecca/.local/bin/uv
mkdir -p "$T/maxtext"
if ! test -x "$U"; then curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/home/rebecca/.local/bin sh; fi
if ! test -f "$T/maxtext/pyproject.toml"; then
 curl -Lf --retry 2 https://github.com/AI-Hypercomputer/maxtext/archive/cc79eb8b0172849875f9dd767946113dc9c40d28.tar.gz -o "$R/maxtext-source.tar.gz"
 tar -xzf "$R/maxtext-source.tar.gz" --strip-components=1 -C "$T/maxtext"
fi
cp "$R/maxengine_qwen35.py" "$T/maxtext/src/maxtext/inference/maxengine/maxengine.py"
if ! test -x "$T/.venv/bin/python"; then "$U" venv --python 3.12.14 "$T/.venv"; fi
"$U" pip install --python "$T/.venv/bin/python" torch==2.14.0+cpu --index-url https://download.pytorch.org/whl/cpu
"$U" pip install --python "$T/.venv/bin/python" -c "$R/runtime-constraints.txt" -e "$T/maxtext[tpu]" wandb==0.30.0 omegaconf==2.3.1 huggingface-hub==1.29.0
"$U" pip install --python "$T/.venv/bin/python" --target "$R/scoring-deps" math-verify==0.9.0 latex2sympy2-extended==1.11.0 antlr4-python3-runtime==4.13.2 sympy==1.14.0 mpmath==1.3.0
"$U" pip install --python "$T/.venv/bin/python" --no-deps 'https://github.com/AI-Hypercomputer/JetStream/archive/29329e8e73820993f77cfc8efe34eb2a73f5de98.zip'
"$T/.venv/bin/python" -c 'from maxtext import pyconfig; from maxtext.inference.offline_engine import OfflineEngine; print("Runtime import validation passed")'
printf '{"phase":"RUNTIME_PREPARED"}\n' > "$R/runtime-ready.json"
