"""Exact user-selected central1 placement, setup only; never legacy training."""
import launch_gemma_central as launch

launch.RUN.update(job_id='gemma4-rlzero-central-prepare-r1', tracking_total_steps=0,
                  wrapper_total_steps=0, tracking_stage='runtime-and-checkpoint-preparation')
launch.PREFIX = 'gemma-rlzero-central-prepare-r1'
launch.RECEIPT = launch.ROOT / (launch.PREFIX + '-launch.json')
launch.ENTRY = 'central_rlzero_prepare.sh'
launch.FILES = [p for p in launch.FILES if p.name != 'central_gemma_entry.sh']
launch.FILES.append(launch.ROOT / launch.ENTRY)

if __name__ == '__main__':
    launch.main()
