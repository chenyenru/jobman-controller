set -eu
sudo mkdir -p /mnt/checkpoint-relay
if ! mountpoint -q /mnt/checkpoint-relay; then sudo mount /dev/disk/by-id/google-checkpoint-relay-ssd /mnt/checkpoint-relay; fi
sudo chown -R rebecca:rebecca /mnt/checkpoint-relay
sudo apt-get -qq update
sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv
mkdir -p /home/rebecca/checkpoint-publisher
python3 -m venv /home/rebecca/checkpoint-publisher/venv
/home/rebecca/checkpoint-publisher/venv/bin/pip -q install huggingface_hub google-cloud-storage
printf 'PUBLISHER_READY\n'
