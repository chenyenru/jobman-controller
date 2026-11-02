#!/usr/bin/env bash
# Start (or restart) the DeepSeek V4.1 Flash domain run as a transient user unit.
# The key comes from ~/.config/deepseek/deepseek.env (DEEPSEEK_API_KEY=...) via EnvironmentFile; this script never reads it.
# Exit code 2 from run.py (blocker: bad key, no balance, budget reached) stops the unit instead of restarting it.
set -euo pipefail
D=/home/rebecca/deepseek-v41-flash-domains-20261023
ENVF=$HOME/.config/deepseek/deepseek.env
UNIT=deepseek-v41-flash-domains-20261023
[ -f "$ENVF" ] || { echo "missing $ENVF"; exit 1; }
systemctl --user reset-failed "$UNIT" 2>/dev/null || true
systemd-run --user --unit "$UNIT" --collect \
  -p EnvironmentFile="$ENVF" -p WorkingDirectory="$D" \
  -p Restart=on-failure -p RestartSec=60 -p RestartPreventExitStatus=2 \
  -p StandardOutput=append:"$D/unit.log" -p StandardError=append:"$D/unit.log" \
  --setenv=WORKERS=48 --setenv=BUDGET_USD=20 --setenv=OFFPEAK_ONLY=1 --setenv=GUARD_MIN=30 \
  "$D/.venv/bin/python" -I -u "$D/run.py"
systemctl --user --no-pager status "$UNIT" | head -5
