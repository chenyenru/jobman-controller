#!/usr/bin/env bash
# Restart a model's run unit right after its next completed trace, so no in-flight generation is lost (workers=1).
m=$1; D=/home/rebecca/nrp-llm-distill-20261022
n0=$(grep -c " ok " $D/models/$m/run.log)
until [ "$(grep -c " ok " $D/models/$m/run.log)" -gt "$n0" ]; do sleep 2; done
systemctl --user stop "nrp-distill-$m"; sleep 1
$D/launch.sh full "$m" && echo "$(date +%T) restarted $m after trace $((n0+1))"
