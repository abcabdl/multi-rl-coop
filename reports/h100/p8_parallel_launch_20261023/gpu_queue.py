"""Tiny GPU job queue for the H200 plan (reports/P7_H200_PLAN_20261020.md).

Jobs (JSON list): {"name", "gpus": n, "cmd": "bash ...", "after": [names]}. A job starts when every job in
"after" has a .done marker and n GPUs from --gpus are free; it runs with CUDA_VISIBLE_DEVICES=<its GPUs>,
JOB_GPUS (same list), JOB_PORT (unique port block of 10) and logs to <state>/<name>.log. Exit 0 -> .done,
otherwise .failed and its dependents are skipped (.skipped). Re-running the queue skips .done jobs, so a
crashed plan resumes after the failed job is fixed and its .failed marker removed.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", type=Path)
    p.add_argument("--gpus", default=os.environ.get("H200_GPUS", "0,1,2,3"))
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--port-base", type=int, default=21000)
    p.add_argument("--gpu-control", type=Path,
                   help="Optional live JSON {gpus: [...]} resource allocation; only idle cards start new jobs")
    args = p.parse_args()
    args.state.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(args.jobs.read_text())
    names = [j["name"] for j in jobs]
    assert len(set(names)) == len(names), "duplicate job names"
    for j in jobs:
        assert set(j.get("after", [])) <= set(names), f"unknown dependency in {j['name']}"
    free = [g for g in args.gpus.split(",") if g]
    running = {}  # name -> (proc, gpus)
    marker = lambda name, kind: args.state / f"{name}.{kind}"  # noqa: E731
    log = lambda msg: print(time.strftime("%FT%TZ", time.gmtime()), msg, flush=True)  # noqa: E731
    for k, j in enumerate(jobs):
        j["port"] = args.port_base + 10 * k

    def controlled_free():
        allocation = json.loads(args.gpu_control.read_text())["gpus"]
        occupied = {g for _, cards in running.values() for g in cards}
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, check=True)
        memory = {a.strip(): int(b) for a, b in (line.split(",") for line in result.stdout.splitlines())}
        return [str(g) for g in allocation if str(g) not in occupied and memory.get(str(g), 101) <= 100]

    while True:
        for name, (proc, gpus) in list(running.items()):
            if proc.poll() is not None:
                marker(name, "done" if proc.returncode == 0 else "failed").write_text(str(time.time()))
                log(f"{name} exit {proc.returncode} (gpus {','.join(gpus)})")
                free.extend(gpus)
                del running[name]
        pending = []
        for j in jobs:
            name = j["name"]
            if name in running or any(marker(name, s).exists() for s in ("done", "failed", "skipped")):
                continue
            deps = j.get("after", [])
            if any(marker(d, s).exists() for d in deps for s in ("failed", "skipped")):
                marker(name, "skipped").write_text("dependency failed")
                log(f"{name} skipped (dependency failed)")
                continue
            pending.append(j)
        if not pending and not running:
            break
        if args.gpu_control:
            free = controlled_free()
        for j in pending:  # ready jobs start in list order; a ready job that does not fit blocks later ones
            if not all(marker(d, "done").exists() for d in j.get("after", [])):
                continue
            if len(free) < j["gpus"]:
                break
            gpus, free[:] = free[:j["gpus"]], free[j["gpus"]:]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus), JOB_GPUS=",".join(gpus),
                       JOB_PORT=str(j["port"]), JOB_NAME=j["name"])
            handle = marker(j["name"], "log").open("a")
            running[j["name"]] = (subprocess.Popen(["bash", "-c", j["cmd"]], env=env, stdout=handle,
                                                   stderr=subprocess.STDOUT), gpus)
            log(f"{j['name']} start on gpus {','.join(gpus)} port {j['port']}")
        time.sleep(10)
    failed = [n for n in names if marker(n, "failed").exists() or marker(n, "skipped").exists()]
    log(f"queue finished; failed/skipped: {failed or 'none'}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
