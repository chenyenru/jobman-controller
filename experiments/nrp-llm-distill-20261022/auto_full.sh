#!/usr/bin/env bash
# Start each model's full 200-prompt run once its smoke run (total=5) has completed without a blocker.
# Duplicate aliases (same served weights as a catalog model, per the smoke responses' `model` field) are not run in full.
D=/home/rebecca/nrp-llm-distill-20261022
FULL=(gemma-small gemma-small-e4b gemma qwen3 qwen3-small gpt-oss kimi glm-5 deepseek-v4-flash minimax-m2 ${EXTRA_FULL:-})
pending=("${FULL[@]}")
while [ ${#pending[@]} -gt 0 ]; do
  left=()
  for m in "${pending[@]}"; do
    read -r total phase < <(python3 -c "import json;s=json.load(open('$D/models/$m/status.json'));print(s['total'],s['phase'])" 2>/dev/null || echo "0 none")
    if [ "$total" = 5 ] && [ "$phase" = complete ] && ! systemctl --user is-active -q "nrp-distill-$m"; then
      "$D/launch.sh" full "$m" >/dev/null 2>&1 && echo "$(date +%T) launched full: $m"
    elif [ "$total" = 5 ] && [ "$phase" = blocked ]; then
      echo "$(date +%T) smoke BLOCKED, not launching: $m"
    elif [ "$total" = 200 ]; then
      :
    else
      left+=("$m")
    fi
  done
  pending=("${left[@]}")
  [ ${#pending[@]} -gt 0 ] && sleep 30
done
echo "$(date +%T) all full runs launched"
