"""Authorized exact east5 placement using the existing single-use launcher."""
from pathlib import Path
import auto_gemma_v6e32_smoke as launch

def configure():
    launch.REGION='us-east5'
    launch.BUCKET='rebecca_east5'
    launch.EXACT_TARGET=('us-east5-b-v6e32-extra-20260915:0','rebecca-jobman-us-east5-b-v6e32-extra-2-r713d1c55727af836cfb8')
    launch.JOB=launch.EXPERIMENT+'-east5-r4'
    launch.OUTPUT='gs://rebecca_east5/afterpretraining/grpo-gsm8k/smoke/'+launch.JOB
    launch.CHECKPOINT='gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/_CHECKPOINT_METADATA'
    launch.MANIFEST=launch.ROOT/'east5-v6e32-validation/launch-manifest.json'

if __name__=='__main__':
    configure()
    launch.main()
