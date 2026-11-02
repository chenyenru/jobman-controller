"""Capture one bounded XProf trace after a specific restored trainer updates."""
import argparse
import json
import os
from pathlib import Path
import re
import time
import resource


def same_process(pid, ticks, token):
    try:
        proc = Path('/proc') / str(pid)
        stat = (proc / 'stat').read_text().split(') ', 1)[1].split()
        env = (proc / 'environ').read_bytes().split(b'\0')
        return stat[19] == ticks and ('GEO3K_DEPLOYMENT_TOKEN=' + token).encode() in env
    except (FileNotFoundError, ProcessLookupError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--start-ticks', required=True)
    parser.add_argument('--token', required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--optimizer-step', type=int, required=True)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if args.output.exists():
        raise RuntimeError('Capture directory already exists; refusing another trace')
    pattern = re.compile(r'\[step (\d+)\] optimizer_step=(\d+) iteration=')
    deadline = time.monotonic() + 4 * 3600
    with args.log.open() as stream:
        identity = os.fstat(stream.fileno())
        partial = ''
        while time.monotonic() < deadline:
            if not same_process(args.pid, args.start_ticks, args.token):
                print('WATCH_STOPPED trainer identity no longer alive', flush=True)
                return
            current = args.log.stat()
            if (current.st_dev, current.st_ino) != (identity.st_dev, identity.st_ino):
                raise RuntimeError('Trainer log identity changed')
            data = partial + stream.read(1024 * 1024)
            lines = data.split('\n')
            partial = lines.pop()
            found = next((m for line in lines if (m := pattern.search(line))
                          and int(m.group(2)) >= args.optimizer_step), None)
            if found:
                print('OPTIMIZER_OBSERVED=' + found.group(0), flush=True)
                # Let the next gradient micro-batches reach steady execution.
                time.sleep(30)
                if not same_process(args.pid, args.start_ticks, args.token):
                    raise RuntimeError('Trainer exited before capture')
                args.output.mkdir(parents=True, exist_ok=False)
                record = {'pid': args.pid, 'start_ticks': args.start_ticks,
                          'claim_token': args.token, 'trigger_optimizer_step': int(found.group(2)),
                          'trigger_rollout_step': int(found.group(1)), 'duration_ms': 3000,
                          'started_at': time.time(), 'server': '127.0.0.1:9999'}
                (args.output / 'capture-request.json').write_text(json.dumps(record, indent=2))
                from xprof.convert import _pywrap_profiler_plugin as profiler
                profiler.trace('127.0.0.1:9999', str(args.output), '', True, 3000, 1,
                               {'host_tracer_level': 2, 'device_tracer_level': 1, 'python_tracer_level': 0})
                print('OPTIMIZER_TRACE_COMPLETE', flush=True)
                return
            time.sleep(15)
    print('WATCH_TIMEOUT no matching optimizer update in four hours', flush=True)


if __name__ == '__main__':
    main()
