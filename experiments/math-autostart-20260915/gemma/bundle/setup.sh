#!/bin/bash
set -euo pipefail
umask 077
R=/home/rebecca/math-autostart-20260915/gemma/worker
T=/home/rebecca/math-autostart-20260915/gemma/runtime
M=/home/rebecca/math-autostart-20260915/gemma/memory
python3 - <<'MOUNT'
import pathlib,subprocess,os
p=pathlib.Path('/home/rebecca/math-autostart-20260915/gemma/memory');p.mkdir(parents=True,exist_ok=True)
if subprocess.run(["mountpoint","-q",str(p)]).returncode!=0:
 assert not any(p.iterdir()),"Nonempty staging directory"
 subprocess.run(["sudo","-n","mount","-t","tmpfs","-o",f"size=160G,mode=700,uid={os.getuid()},gid={os.getgid()}","math-sft-staging",str(p)],check=True)
MOUNT
bash "$R/runtime_only.sh"
"$T/.venv/bin/python" "$R/download.py"
cd "$T/maxtext"
JAX_PLATFORMS=cpu "$T/.venv/bin/python" -u -m maxtext.checkpoint_conversion.to_maxtext src/maxtext/configs/base.yml model_name=gemma4-26b use_multimodal=false scan_layers=false skip_jax_distributed_system=true base_output_directory="$M/native" --hf_model_path="$M/hf" --lazy_load_tensors=true --save_dtype=bfloat16 --simulated_cpu_devices_count=4
