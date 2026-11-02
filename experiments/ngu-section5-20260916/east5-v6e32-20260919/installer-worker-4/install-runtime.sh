#!/bin/bash
set -euo pipefail
umask 077
T=/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5
S=/home/rebecca/ngu-section5-20260916/east5-v6e32-20260919/installer-worker-4
U=/home/rebecca/.local/bin/uv
python3 -m pip install --user uv==0.11.26
mkdir -p "$T/maxtext"
if ! test -f "$T/maxtext/pyproject.toml"; then
 curl -Lf --retry 2 --max-time 180 https://github.com/AI-Hypercomputer/maxtext/archive/cc79eb8b0172849875f9dd767946113dc9c40d28.tar.gz -o "$S/maxtext.tar.gz"
 tar -xzf "$S/maxtext.tar.gz" --strip-components=1 -C "$T/maxtext"
fi
cp "$S/maxengine.py" "$T/maxtext/src/maxtext/inference/maxengine/maxengine.py"
cp "$S/qwen3_5-cache-fixed.py" "$T/maxtext/src/maxtext/models/qwen3_5.py"
cp "$S/nnx_decoders-cache-fixed.py" "$T/maxtext/src/maxtext/layers/nnx_decoders.py"
if ! test -x "$T/venv/bin/python"; then "$U" venv --python /home/rebecca/ngu-section5-20260916/east5-v6e32-20260919/python-3.12.14/python/bin/python3.12 "$T/venv"; fi
"$U" pip install --python "$T/venv/bin/python" torch==2.11.0+cpu torchvision==0.26.0+cpu --index-url https://download.pytorch.org/whl/cpu
"$U" pip install --python "$T/venv/bin/python" --no-deps -r "$S/replica-deps.txt"
"$U" pip install --python "$T/venv/bin/python" --no-deps -e "$T/maxtext"
"$U" pip install --python "$T/venv/bin/python" --no-deps https://github.com/AI-Hypercomputer/JetStream/archive/29329e8e73820993f77cfc8efe34eb2a73f5de98.zip
VLLM_TARGET_DEVICE=tpu "$U" pip install --python "$T/venv/bin/python" --no-deps --no-build-isolation git+https://github.com/vllm-project/vllm@0ba2aa35a81dcc3246b26291368b53fa2389c7d7
"$U" pip install --python "$T/venv/bin/python" --no-deps https://github.com/vllm-project/tpu-inference/archive/7ecc401e6faefe3f793f3e4a8e6e2dbc49eca868.zip
"$U" pip install --python "$T/venv/bin/python" --no-deps -e "$T/maxtext/src/maxtext/integration/vllm"
JAX_PLATFORMS=cpu "$T/venv/bin/python" "$S/check-runtime.py"

"$U" venv --python /home/rebecca/ngu-section5-20260916/east5-v6e32-20260919/python-3.12.14/python/bin/python3.12 /home/rebecca/ngu-section5-20260916/scorer-venv
"$U" pip install --python /home/rebecca/ngu-section5-20260916/scorer-venv/bin/python sympy==1.14.0 antlr4-python3-runtime==4.11.0 mpmath==1.3.0

"$U" pip install --python "$T/venv/bin/python" wandb==0.23.1
