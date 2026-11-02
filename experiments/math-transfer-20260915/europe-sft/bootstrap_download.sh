#!/usr/bin/env bash
set -euo pipefail
umask 077
R=/home/rebecca/math-transfer-20260915
mkdir -p "$R"
if ! test -x /home/rebecca/.local/bin/uv; then
 curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/home/rebecca/.local/bin sh
fi
if ! test -x "$R/download-venv/bin/python"; then /home/rebecca/.local/bin/uv venv --python 3.12 "$R/download-venv"; fi
/home/rebecca/.local/bin/uv pip install --python "$R/download-venv/bin/python" huggingface-hub==1.31.0
exec "$R/download-venv/bin/python" -u "$R/download_checkpoint.py"
