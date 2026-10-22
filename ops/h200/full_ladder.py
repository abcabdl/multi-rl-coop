"""Registered lr ladder for the full-parameter run (plan §3.3). Reads the first run's training log and its
positive-control verdict and writes <root>/ladder.json with the retry lr (or none):
  healthy (no abort, format >= .95 over the last 5 iterations) and L gate passed -> no retry
  healthy and L gate failed                                                      -> retry at 1e-5
  unhealthy                                                                      -> retry at 2e-6
usage: full_ladder.py <root> <first run dir> <positive json>"""
import json
from pathlib import Path
import sys

root, run, positive = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
log = [json.loads(l) for l in (run / "iterations.jsonl").read_text().splitlines()] if (run / "iterations.jsonl").exists() else []
healthy = len(log) == 20 and min(r["format_rate"] for r in log[-5:]) >= .95
passed = positive.exists() and json.loads(positive.read_text())["passed"] >= 1
retry = None if healthy and passed else ("1e-5" if healthy else "2e-6")
out = dict(first_run=str(run), iterations=len(log), healthy=healthy, positive_passed=passed, retry_lr=retry)
(root / "ladder.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
