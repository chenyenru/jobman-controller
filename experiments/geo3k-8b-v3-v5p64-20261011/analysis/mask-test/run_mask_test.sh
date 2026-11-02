#!/usr/bin/env bash
# Runs on worker 7 (CPU only). 1) our JAX model (both masks), 2) HF reference in a separate torch venv, 3) compare.
set -euo pipefail
D=/home/rebecca/mask-test; R=/home/rebecca/geo3k-8b-v3-v5p64-20261011; V=/home/rebecca/geo3k-8b-v5p64-20261009/venv
N=${1:-4}; TV=${2:-4.57.1}
cd $D
if [[ ! -x $D/hfref-venv/bin/python ]]; then
  python3 -m venv $D/hfref-venv
  $D/hfref-venv/bin/pip install -q --upgrade pip
  $D/hfref-venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  $D/hfref-venv/bin/pip install -q "transformers==$TV" pillow safetensors numpy
fi
export JAX_PLATFORMS=cpu PYTHONPATH=$R:$R/source HF_HOME=$R/hf-cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=48
nice -n 10 $V/bin/python -u ours_prep_and_forward.py $R $D/out $N
nice -n 10 $D/hfref-venv/bin/python -u hf_forward.py $R/model $D/out
$V/bin/python compare.py $D/out
echo MASK_TEST_DONE
