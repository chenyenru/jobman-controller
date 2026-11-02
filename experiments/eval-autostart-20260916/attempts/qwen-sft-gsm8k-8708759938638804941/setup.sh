#!/usr/bin/env bash
set -euo pipefail
umask 077
R=/home/rebecca/eval-autostart-20260916/attempts/qwen-sft-gsm8k-8708759938638804941
T=/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5
U=/home/rebecca/.local/bin/uv
mkdir -p "$T/maxtext" "$R/memory"
if ! mountpoint -q "$R/memory"; then sudo -n mount -t tmpfs -o size=250G,mode=700,uid=$(id -u),gid=$(id -g) tmpfs "$R/memory"; fi
if ! test -x "$U"; then curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/home/rebecca/.local/bin sh; fi
if ! test -f "$T/maxtext/pyproject.toml"; then curl -Lf --retry 2 https://github.com/AI-Hypercomputer/maxtext/archive/cc79eb8b0172849875f9dd767946113dc9c40d28.tar.gz -o "$R/maxtext.tar.gz"; tar -xzf "$R/maxtext.tar.gz" --strip-components=1 -C "$T/maxtext"; fi
cp "$R/maxengine.py" "$T/maxtext/src/maxtext/inference/maxengine/maxengine.py"
if ! test -x "$T/venv/bin/python"; then "$U" venv --python 3.12.14 "$T/venv"; fi
"$U" pip install --python "$T/venv/bin/python" torch==2.11.0+cpu torchvision==0.26.0+cpu --index-url https://download.pytorch.org/whl/cpu
"$U" pip install --python "$T/venv/bin/python" --no-deps -r "$R/replica-deps.txt"
"$U" pip install --python "$T/venv/bin/python" --no-deps -e "$T/maxtext"
"$U" pip install --python "$T/venv/bin/python" --no-deps 'https://github.com/AI-Hypercomputer/JetStream/archive/29329e8e73820993f77cfc8efe34eb2a73f5de98.zip'
VLLM_TARGET_DEVICE=tpu "$U" pip install --python "$T/venv/bin/python" --no-deps --no-build-isolation 'git+https://github.com/vllm-project/vllm@0ba2aa35a81dcc3246b26291368b53fa2389c7d7'
"$U" pip install --python "$T/venv/bin/python" --no-deps 'https://github.com/vllm-project/tpu-inference/archive/7ecc401e6faefe3f793f3e4a8e6e2dbc49eca868.zip'
"$U" pip install --python "$T/venv/bin/python" --no-deps -e "$T/maxtext/src/maxtext/integration/vllm"
cp "$R/qwen3_5-cache-fixed.py" "$T/maxtext/src/maxtext/models/qwen3_5.py"
cp "$R/nnx_decoders-cache-fixed.py" "$T/maxtext/src/maxtext/layers/nnx_decoders.py"
JAX_PLATFORMS=cpu "$T/venv/bin/python" "$R/check_runtime.py"
echo Runtime_ready
