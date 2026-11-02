#!/usr/bin/env bash
# Host sampler (read-only): every 0.5 s, PSI totals, selected vmstat counters, load, and the benchmark process's
# thread states (D = uninterruptible). Stops when the benchmark exits or after 45 min.
out=$1; end=$(( $(date +%s) + 2700 ))
while [ "$(date +%s)" -lt "$end" ]; do
  pid=$(pgrep -u rebecca -f "[b]ench_stall.py" | head -1)
  ts=$(date +%s.%N)
  psi=$(for r in memory io cpu; do awk -v r=$r '/^some/{split($5,a,"=");printf "%s_some=%s ",r,a[2]} /^full/{split($5,a,"=");printf "%s_full=%s ",r,a[2]}' /proc/pressure/$r; done)
  vm=$(grep -E '^(compact_stall|allocstall_movable|allocstall_normal|pgscan_direct|pgmajfault|thp_fault_alloc|pgfault) ' /proc/vmstat | tr ' \n' '= ')
  st=""; if [ -n "$pid" ]; then st=$(cat /proc/$pid/task/*/stat 2>/dev/null | awk '{c[$3]++} END{for(k in c)printf "%s:%d,",k,c[k]}'); fi
  echo "$ts pid=$pid $psi $vm states=$st load=$(cut -d' ' -f1 /proc/loadavg)" >> "$out"
  [ -z "$pid" ] && [ -s "$out" ] && [ "$(wc -l < "$out")" -gt 600 ] && break
  sleep 0.5
done
