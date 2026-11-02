"""Authorized central1 retry of the one-update Gemma smoke."""
import auto_gemma_v6e32_smoke as launch

def configure():
    launch.REGION='us-central1'
    launch.BUCKET='rebecca_central1'
    launch.EXACT_TARGET=('us-central1-b-v6e32-two-20260914:0','rebecca-jobman-us-central1-b-v6e32-two--ra98bfe414c9e04ed32b4')
    launch.JOB=launch.EXPERIMENT+'-central-r5'
    launch.OUTPUT='gs://rebecca_central1/afterpretraining/grpo-gsm8k/smoke/'+launch.JOB
    launch.MANIFEST=launch.ROOT/'central-v6e32-r5-validation/launch-manifest.json'

if __name__=='__main__':
    configure()
    launch.main()
