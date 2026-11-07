#!/usr/bin/env bash
# Weekly pruning of disposable directories on the controller root disk.
# Run by safe-cache-cleanup.service after the uv cache prune.
#   - VS Code remote server builds: keep the 2 newest, never one a process uses.
#   - Claude session scratch dirs: remove dirs with nothing written for 7 days
#     and no open handles.
# Pass --dry-run to only print what would be removed.
set -euo pipefail

DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
KEEP_VSCODE=2
SCRATCH_IDLE_DAYS=7
VSCODE_SERVERS=/home/rebecca/.vscode-server/cli/servers
CLAUDE_TMP=/tmp/claude-$(id -u)

log() { echo "prune-disposable-dirs: $*"; }

remove() {
  local dir=$1 why=$2 size
  size=$(du -xsh -- "$dir" 2>/dev/null | cut -f1)
  if (( DRY )); then
    log "would remove $dir ($size, $why)"
  else
    rm -rf -- "${dir:?}"
    log "removed $dir ($size, $why)"
  fi
}

# True if any process other than this script has its exe, cwd or command line
# under $1.
dir_in_use() {
  local dir=$1 p pid
  for p in /proc/[0-9]*; do
    pid=${p#/proc/}
    [[ $pid == "$$" || $pid == "$BASHPID" ]] && continue
    if [[ "$(readlink "$p/exe" 2>/dev/null)" == "$dir"/* ]] ||
       [[ "$(readlink "$p/cwd" 2>/dev/null)" == "$dir"* ]] ||
       tr '\0' ' ' 2>/dev/null < "$p/cmdline" | grep -qF -- "$dir/"; then
      return 0
    fi
  done
  return 1
}

if [[ -d $VSCODE_SERVERS ]]; then
  mapfile -t builds < <(find "$VSCODE_SERVERS" -mindepth 1 -maxdepth 1 -type d \
    -name 'Stable-*' -printf '%T@ %p\n' | sort -rn | cut -d' ' -f2-)
  for dir in "${builds[@]:$KEEP_VSCODE}"; do
    if dir_in_use "$dir"; then
      log "keeping $dir (in use)"
    else
      remove "$dir" "old VS Code server build"
    fi
  done
fi

if [[ -d $CLAUDE_TMP ]]; then
  uuid='^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
  for dir in "$CLAUDE_TMP"/*/*/; do
    dir=${dir%/}
    [[ $(basename -- "$dir") =~ $uuid ]] || continue
    [[ -n $(find "$dir" -newermt "-$SCRATCH_IDLE_DAYS days" -print -quit 2>/dev/null) ]] && continue
    if [[ -n $(lsof -t +D "$dir" 2>/dev/null) ]] || dir_in_use "$dir"; then
      log "keeping $dir (open handles)"
      continue
    fi
    remove "$dir" "Claude scratch idle >${SCRATCH_IDLE_DAYS}d"
  done
fi

log "done; root free: $(df -h --output=avail / | tail -1 | tr -d ' ')"
