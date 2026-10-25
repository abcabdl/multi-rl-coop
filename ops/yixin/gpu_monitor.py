#!/usr/bin/env python3
"""Every N seconds (default 600 = 10 min), record per-GPU memory use and power from nvidia-smi into a CSV,
and summarise the log on demand. Standard library only.

record :  python3 gpu_monitor.py record [--interval 600] [--out gpu_log.csv]
          (run it in tmux: tmux new -s gpumon; Ctrl+B then D to detach; stop with Ctrl+C inside the session)
summary:  python3 gpu_monitor.py summary [--out gpu_log.csv] [--since "2026-10-24 08:00"]

CSV columns: time, gpu, name, mem_used_mib, mem_total_mib, mem_pct, power_w, power_limit_w, power_pct, util_pct
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime

FIELDS = ["time", "gpu", "name", "mem_used_mib", "mem_total_mib", "mem_pct", "power_w", "power_limit_w",
          "power_pct", "util_pct"]
QUERY = "index,name,memory.used,memory.total,power.draw,power.limit,utilization.gpu"


def num(text):
    try:
        return float(text)
    except ValueError:  # "[N/A]" and similar
        return None


def sample():
    out = subprocess.run(["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60, check=True).stdout
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for line in out.strip().splitlines():
        idx, name, used, total, power, limit, util = [x.strip() for x in line.split(",")]
        used, total, power, limit, util = map(num, (used, total, power, limit, util))
        pct = lambda a, b: round(100 * a / b, 1) if a is not None and b else ""  # noqa: E731
        rows.append(dict(time=now, gpu=idx, name=name, mem_used_mib=used, mem_total_mib=total,
                         mem_pct=pct(used, total), power_w=power, power_limit_w=limit, power_pct=pct(power, limit),
                         util_pct=util))
    return rows


def record(args):
    new = not os.path.exists(args.out)
    while True:
        try:
            rows = sample()
        except Exception as exc:  # keep logging even if one call fails
            print(f"{datetime.now():%F %T} nvidia-smi failed: {exc}", file=sys.stderr, flush=True)
            rows = []
        if rows:
            with open(args.out, "a", newline="") as f:
                w = csv.DictWriter(f, FIELDS)
                if new:
                    w.writeheader()
                    new = False
                w.writerows(rows)
            print(f"{rows[0]['time']}  " + "  ".join(
                f"GPU{r['gpu']}: mem {r['mem_pct']}% power {r['power_w']}W" for r in rows), flush=True)
        time.sleep(args.interval)


def summary(args):
    with open(args.out) as f:
        rows = [r for r in csv.DictReader(f) if not args.since or r["time"] >= args.since]
    if not rows:
        sys.exit("no samples")
    print(f"{len({r['time'] for r in rows})} samples, {rows[0]['time']} .. {rows[-1]['time']}")
    print(f"{'GPU':>4} {'mem% avg':>9} {'mem% max':>9} {'power W avg':>12} {'power W max':>12} {'power% avg':>11} "
          f"{'util% avg':>10}")
    for g in sorted({r["gpu"] for r in rows}, key=int):
        rs = [r for r in rows if r["gpu"] == g]
        col = lambda k: [float(r[k]) for r in rs if r[k] not in ("", "None")]  # noqa: E731
        avg = lambda v: sum(v) / len(v) if v else float("nan")  # noqa: E731
        mem, pw, pp, ut = col("mem_pct"), col("power_w"), col("power_pct"), col("util_pct")
        print(f"{g:>4} {avg(mem):>9.1f} {max(mem, default=float('nan')):>9.1f} {avg(pw):>12.1f} "
              f"{max(pw, default=float('nan')):>12.1f} {avg(pp):>11.1f} {avg(ut):>10.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("record", "summary"))
    p.add_argument("--interval", type=int, default=600, help="seconds between samples (default 600)")
    p.add_argument("--out", default="gpu_log.csv")
    p.add_argument("--since", help='summary only: "YYYY-MM-DD HH:MM" lower bound')
    a = p.parse_args()
    (record if a.mode == "record" else summary)(a)
