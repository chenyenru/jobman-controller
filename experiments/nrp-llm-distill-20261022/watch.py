"""Exit (printing why) when the NRP trial needs attention: a run blocked, a unit died before finishing, a model has
made no progress for STALL_MIN while running, a model completed since the watcher started, or HEARTBEAT_H elapsed."""
import json, subprocess, sys, time
from pathlib import Path
P = Path(__file__).parent
FULL = ["gemma-small", "gemma-small-e4b", "gemma", "qwen3", "qwen3-small", "gpt-oss", "kimi", "glm-5", "deepseek-v4-flash", "minimax-m2"]
STALL_MIN, HEARTBEAT_H = 75, float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
def st(m):
    try: return json.loads((P / "models" / m / "status.json").read_text())
    except Exception: return {}
def active(m):
    return subprocess.run(["systemctl", "--user", "is-active", "-q", f"nrp-distill-{m}"]).returncode == 0
def newest_ok(m):
    ts = [f.stat().st_mtime for f in (P / "models" / m / "responses").glob("*.json")]
    return max(ts) if ts else 0
t0 = time.time()
warned_fail = set()
was_complete = {m for m in FULL if st(m).get("phase") == "complete" and st(m).get("total") == 200}
while True:
    msgs = []
    for m in FULL:
        s = st(m)
        if s.get("phase") == "blocked":
            msgs.append(f"{m}: BLOCKED {str(s.get('blocker'))[:300]}")
        elif s.get("total") == 200 and s.get("phase") == "complete" and m not in was_complete:
            msgs.append(f"{m}: COMPLETE 200/200")
        elif not active(m) and s.get("phase") != "complete":
            msgs.append(f"{m}: unit not active, phase={s.get('phase')} done={s.get('completed')}/{s.get('total')}")
        elif (s.get("failures_since_progress") or 0) >= 10 and m not in warned_fail:
            warned_fail.add(m)
            msgs.append(f"{m}: {s['failures_since_progress']} failures since last progress (last_error={str(s.get('last_error'))[:200]})")
        elif active(m) and time.time() - newest_ok(m) > STALL_MIN * 60:
            msgs.append(f"{m}: no response written for {STALL_MIN} min (last_error={str(s.get('last_error'))[:200]})")
    if msgs or time.time() - t0 > HEARTBEAT_H * 3600:
        print("\n".join(msgs) or f"heartbeat after {HEARTBEAT_H} h")
        for m in FULL:
            s = st(m)
            print(f"  {m:18} {s.get('phase')} {s.get('completed')}/{s.get('total')} errs={s.get('transient_errors')}")
        break
    time.sleep(300)
