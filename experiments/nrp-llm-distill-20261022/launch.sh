#!/usr/bin/env bash
# Usage: launch.sh probe [model...]   — pin served context lengths (no generation), then rebuild manifests
#        launch.sh smoke [model...]   — the 5 prompts in smoke_uids.txt, one user unit per model
#        launch.sh full  [model...]   — all 200 prompts (smoke responses are reused: same manifest, resumable)
# The key reaches the process only through systemd's EnvironmentFile ($NRP_ENV_FILE, line NRP_API_KEY=...).
set -euo pipefail
D=/home/rebecca/nrp-llm-distill-20261022
ENVFILE=${NRP_ENV_FILE:-/home/rebecca/.config/nrp-llm/nrp.env}
mode=${1:?probe|smoke|full}; shift
if [ $# -gt 0 ]; then models=("$@"); else
  mapfile -t models < <(python3 -c "import json;print('\n'.join(json.load(open('$D/models.json'))['models']))"); fi
case $mode in
  probe)
    systemd-run --user --wait --collect --pipe -p EnvironmentFile="$ENVFILE" --working-directory=$D \
      --unit nrp-distill-probe /usr/bin/python3 probe.py "${models[@]}"
    python3 $D/build_manifests.py "${models[@]}" ;;
  smoke|full)
    for m in "${models[@]}"; do
      extra=(); [ "$mode" = smoke ] && extra=(--uids-file smoke_uids.txt)
      systemctl --user is-active -q "nrp-distill-$m" && { echo "$m: already running"; continue; }
      systemd-run --user --collect -p EnvironmentFile="$ENVFILE" --working-directory=$D --unit "nrp-distill-$m" \
        -p StandardOutput=append:$D/models/$m/stdout.log -p StandardError=append:$D/models/$m/stdout.log \
        /usr/bin/python3 run.py "models/$m" "${extra[@]}"
    done ;;
  *) echo "unknown mode $mode" >&2; exit 64 ;;
esac
