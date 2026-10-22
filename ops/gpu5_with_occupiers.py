#!/usr/bin/env python3
"""Per-card Phase 2 handoff; old wrapper and occupier commands remain untouched."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

WORKSPACE = Path('/NAS2020/Workspaces/DMGroup/runzhezhang/coop-rl-20260922')
OCCUPY = '/NAS2020/Workspaces/DMGroup/runzhezhang/occupy.py'
CUDA_ENV_KEYS = ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER')


def holder_cuda_environment(pid):
    # Preserve only device routing; never archive unrelated environment secrets.
    entries = (Path('/proc') / str(pid) / 'environ').read_bytes().split(b'\0')
    environment = dict(item.split(b'=', 1) for item in entries if b'=' in item)
    return {key: environment[key.encode()].decode() for key in CUDA_ENV_KEYS if key.encode() in environment}


def restoration_environment(parent, original_cuda):
    environment = {k: v for k, v in parent.items() if k not in CUDA_ENV_KEYS}
    environment.update(original_cuda)
    return environment


def memory(gpu):
    text = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.used',
                                    '--format=csv,noheader,nounits'], text=True, timeout=15)
    return int(text.strip())


def holders(gpu):
    found = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            argv = [x.decode() for x in (p / 'cmdline').read_bytes().split(bytes([0])) if x]
            if len(argv) > 3 and argv[1] == OCCUPY and '--device' in argv:
                if argv[argv.index('--device') + 1] == str(gpu):
                    found.append((int(p.name), argv))
        except (OSError, ValueError, UnicodeError):
            pass
    return found


def wait_memory(gpu, predicate, seconds=90):
    deadline = time.monotonic() + seconds
    while True:
        used = memory(gpu)
        if predicate(used):
            return used
        if time.monotonic() >= deadline:
            raise RuntimeError(f'GPU{gpu} memory gate failed: {used}')
        time.sleep(2)


def descendants(pid):
    children = {}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            text = (p / 'stat').read_text()
            parent = int(text[text.rfind(')') + 2:].split()[1])
            children.setdefault(parent, []).append(int(p.name))
        except (OSError, ValueError, IndexError):
            pass
    found = [pid]
    for item in found:
        found.extend(children.get(item, []))
    return found


def process_groups(pid):
    groups = set()
    for child in descendants(pid):
        try:
            group = os.getpgid(child)
            if group != os.getpgrp():
                groups.add(group)
        except ProcessLookupError:
            pass
    return groups


def stop_groups(groups, sig):
    for group in groups:
        try:
            os.killpg(group, sig)
        except ProcessLookupError:
            pass


def run(gpu, command, output, seconds=17400, dry_run=False, residual_mib=1200):
    # residual_mib: memory other users keep on the card; the job starts once usage falls below it.
    if gpu not in (0, 1) or not 1 <= seconds <= 17400:
        raise ValueError('only physical GPU0/1; reserve 10 minutes inside the 5-hour limit')
    if not command and not dry_run:
        raise ValueError('command required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    # Shared global lock excludes the legacy two-card wrapper; each card is exclusive.
    with (WORKSPACE / 'gpu5_occupier_handoff.lock').open('a+') as global_lock, (
            WORKSPACE / f'gpu5_occupier_handoff_gpu{gpu}.lock').open('a+') as card_lock:
        fcntl.flock(global_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(card_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current, before = holders(gpu), memory(gpu)
        if not current or before < 20000:
            raise RuntimeError('healthy existing occupier(s) required')
        if len({tuple(argv) for _, argv in current}) != 1:
            raise RuntimeError('occupier commands differ; restoration is ambiguous')
        original_cuda = [holder_cuda_environment(pid) for pid, _ in current]
        if any(environment != original_cuda[0] for environment in original_cuda):
            raise RuntimeError('occupier CUDA environments differ; restoration is ambiguous')
        evidence = {'gpu': gpu, 'before_mib': before, 'holder_pids': [pid for pid, _ in current],
                    'holder_command': current[0][1], 'holder_cuda_environment': original_cuda[0],
                    'seconds_limit': seconds, 'dry_run': dry_run, 'residual_mib': residual_mib}
        (output / 'gpu_before.json').write_text(json.dumps(evidence, indent=2))
        if dry_run:
            return 0
        job, groups, released = None, set(), time.monotonic()
        result = 1
        try:
            for pid, _ in current:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            wait_memory(gpu, lambda used: used < residual_mib)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID')
            job = subprocess.Popen(command, cwd=WORKSPACE / 'v2', env=env, start_new_session=True)
            while job.poll() is None:
                groups.update(process_groups(job.pid))
                if time.monotonic() - released >= seconds:
                    raise TimeoutError('GPU window expired')
                time.sleep(1)
            result = job.returncode
        finally:
            # Always stop recorded descendant groups, even if the runner already exited.
            if job:
                groups.update(process_groups(job.pid))
                stop_groups(groups, signal.SIGTERM)
                try:
                    job.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
                time.sleep(2)
                stop_groups(groups, signal.SIGKILL)
                job.wait(timeout=15)
            wait_memory(gpu, lambda used: used < residual_mib)
            with (output / 'occupier.log').open('ab') as log:
                restored = subprocess.Popen(current[0][1], stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                            env=restoration_environment(os.environ, original_cuda[0]))
            after = wait_memory(gpu, lambda used: used >= 20000)
            elapsed = time.monotonic() - released
            evidence.update(after_mib=after, restored_pid=restored.pid, released_seconds=elapsed,
                            restored=bool(holders(gpu)), job_exit_code=result)
            (output / 'gpu_after.json').write_text(json.dumps(evidence, indent=2))
            print(json.dumps(evidence), flush=True)
            if elapsed > 18000:
                raise RuntimeError('GPU window exceeded five-hour hard limit')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True, choices=(0, 1))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=17400)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--residual-mib', type=int, default=1200,
                        help='usage left by other users that the job tolerates (default: card must be empty)')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    return run(args.gpu, command, args.output, args.seconds, args.dry_run, args.residual_mib)


if __name__ == '__main__':
    raise SystemExit(main())
