#!/bin/bash
set -euo pipefail
umask 077
R=/home/rebecca/math-autostart-20260915/qwen/worker
T=/home/rebecca/math-autostart-20260915/qwen/runtime
M=/home/rebecca/math-autostart-20260915/qwen/memory
python3 - <<'MOUNT'
import pathlib,subprocess,os
p=pathlib.Path('/home/rebecca/math-autostart-20260915/qwen/memory');p.mkdir(parents=True,exist_ok=True)
if subprocess.run(["mountpoint","-q",str(p)]).returncode!=0:
 assert not any(p.iterdir()),"Nonempty staging directory"
 subprocess.run(["sudo","-n","mount","-t","tmpfs","-o",f"size=160G,mode=700,uid={os.getuid()},gid={os.getgid()}","math-sft-staging",str(p)],check=True)
MOUNT
bash "$R/runtime_only.sh"
"$T/.venv/bin/python" "$R/download.py"
