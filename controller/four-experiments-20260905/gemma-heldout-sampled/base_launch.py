"""Launch the matched sampled base evaluation in its own output directory."""
from pathlib import Path
import subprocess
source=Path('/home/rebecca/gemma98k-heldout-sampled-k1-13b2989/launch.sh').read_text()
source=source.replace('cd /home/rebecca/gemma98k-heldout-sampled-k1-13b2989','cd /home/rebecca/gemma-base-heldout-sampled-k1-20260907')
source=source.replace('-u run.py','-u base_run.py')
raise SystemExit(subprocess.call(['bash','-c',source]))
