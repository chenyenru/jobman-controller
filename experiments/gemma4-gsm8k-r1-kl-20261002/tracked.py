"""Tracked wrapper: combined persistent log + atomic status (identity, heartbeat, phase, exit code, progress)."""
import json, os, subprocess, sys, threading, time
from pathlib import Path

R = Path(__file__).resolve().parent
TASK = json.loads((R / 'task.json').read_text())
LOG, STATUS = R / 'worker.log', R / 'worker.status.json'


def atomic(p, v):
  t = p.with_name('.' + p.name + '.tmp'); t.write_text(json.dumps(v, sort_keys=True) + '\n'); os.replace(t, p)


def snapshot(exit_code=None):
  try: progress = json.loads((R / 'progress.json').read_text())
  except Exception: progress = {}
  return dict(experiment=TASK['experiment'], session=TASK['session'], tpu=TASK['tpu'], instance_id=TASK.get('instance_id'), worker=0,
              pid=os.getpid(), heartbeat=time.time(), phase=('EXITED' if exit_code else progress.get('phase', 'STARTING')) if exit_code is not None else progress.get('phase', 'STARTING'),
              exit_code=exit_code, shards_done=progress.get('shards_done'), shards_total=progress.get('shards_total'),
              progress_updated_at=progress.get('updated_at'), wandb_url=progress.get('wandb_url'), log=str(LOG))


def main():
  with LOG.open('ab') as log:
    child = subprocess.Popen(sys.argv[1:], stdout=log, stderr=subprocess.STDOUT, cwd=R)
    stop = threading.Event()

    def beat():
      while not stop.wait(15): atomic(STATUS, snapshot())
    atomic(STATUS, snapshot()); threading.Thread(target=beat, daemon=True).start()
    code = child.wait(); stop.set()
  atomic(STATUS, snapshot(code))
  sys.exit(code)


if __name__ == '__main__':
  main()
