#!/usr/bin/env bash
# Grade every model directory with its (unchanged) grade.py, then rebuild comparison.md/json.
set -euo pipefail
D=/home/rebecca/nrp-llm-distill-20261022
PY=/home/rebecca/gemma4-base-deepscaler-eval-asia-20261005/score-venv/bin/python
for m in "$D"/models/*/; do (cd "$m" && nice -n 10 $PY grade.py >/dev/null); done
python3 "$D/aggregate.py"
