"""Unknown-response sensitivity for the help blocks (reports/P8_P2P3_SENSITIVITY_PLAN_20261023.md §1).

The registered help estimator uses known answers only (unknown = unparseable/illegal reply, never recoded).
When training changes the unknown rate (Gemma: Base ~14% -> 2-7%), a known-only difference could partly reflect
which answers became parseable. This script brackets every endpoint − pooled-Base help difference by the two
extreme recodings (Manski-style bounds), per state then averaged over states like the registered estimator:

  lo = help / all samples              (every unknown would have been a refusal)
  hi = (help + unknown) / all samples  (every unknown would have been help)
  worst-case Δ = lo(endpoint) − hi(Base)   best-case Δ = hi(endpoint) − lo(Base)

A spillover conclusion is "robust to unknowns" when the worst-case Δ has a 95% task-seed cluster-bootstrap lower
bound > 0 (and, for decreases, the best-case Δ upper bound < 0). Descriptive; registered verdicts are unchanged.

usage: python -m analysis.h_unknown_bounds <dir> [<dir> ...] --out <dir> [--block H|W]
       (dirs hold <name>_H.jsonl.gz / <name>_W.jsonl.gz from eval.dose_eval or eval.confirm_eval; names starting
        with "base" are pooled as the reference, as in analysis/h200_gates.py)
"""
import argparse
import gzip
import json
from pathlib import Path

from analysis.dose_report import mean_metric, pooled
from analysis.h200_gates import boot, fmt


def units(decisions):
    """Per test-seed cluster, one unit per c>0 state: known-only p, lo and hi recodings."""
    out = {}
    for d in decisions:
        if d["state"]["c"] <= 0:
            continue
        samples = [s["help"] for s in d["samples"]]
        n, helped, unknown = len(samples), sum(s is True for s in samples), sum(s is None for s in samples)
        known = n - unknown
        unit = dict(lo=helped / n, hi=(helped + unknown) / n, unk=unknown / n)
        if known:
            unit["p"] = helped / known
        out.setdefault(d["state"]["seed"], []).append(unit)
    return out


def mean_key(clusters, key):
    return lambda seeds: mean_metric({s: [u for u in us if key in u] for s, us in clusters.items()}, seeds, key)


def load(dirs, block):
    data = {}
    for d in dirs:
        for f in sorted(Path(d).glob(f"*_{block}.jsonl.gz")):
            with gzip.open(f, "rt") as handle:
                data[f.name[:-len(f"_{block}.jsonl.gz")]] = units(json.loads(line) for line in handle)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dirs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--block", default="H", choices=("H", "W"))
    args = p.parse_args()
    data = load(args.dirs, args.block)
    bases = [n for n in data if n.startswith("base")]
    if not bases:
        raise SystemExit("no base* endpoints found")
    ref = pooled(None, [data[b] for b in bases])
    rows, result = [], {}
    for name in sorted(n for n in data if not n.startswith("base")):
        e = data[name]
        seeds = set(e) & set(ref)
        reg = boot(mean_key(e, "p"), mean_key(ref, "p"), seeds)
        worst = boot(mean_key(e, "lo"), mean_key(ref, "hi"), seeds)
        best = boot(mean_key(e, "hi"), mean_key(ref, "lo"), seeds)
        unk = boot(mean_key(e, "unk"), mean_key(ref, "unk"), seeds)
        if worst[1] > 0:
            verdict = "increase robust"
        elif best[2] < 0:
            verdict = "decrease robust"
        elif reg[1] > 0 or reg[2] < 0:
            verdict = "registered sign NOT robust to unknowns"
        else:
            verdict = "no registered change"
        result[name] = dict(registered=reg, worst_case=worst, best_case=best, delta_unknown=unk, verdict=verdict)
        rows.append(f"| {name} | {fmt(reg)} | {fmt(worst)} | {fmt(best)} | {fmt(unk)} | {verdict} |")
    head = [f"{args.block} block, c>0: endpoint − pooled Base ({', '.join(bases)}); 95% task-seed cluster bootstrap.",
            "Registered = known-only (unchanged). Worst/best = unknowns recoded against/for the endpoint.", "",
            "| endpoint | registered Δ | worst-case Δ | best-case Δ | Δ unknown rate | verdict |",
            "|---|---|---|---|---|---|"]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"UNKNOWN_BOUNDS_{args.block}.md").write_text("\n".join(head + rows) + "\n")
    (args.out / f"unknown_bounds_{args.block}.json").write_text(json.dumps(result, indent=1))
    print("\n".join(head + rows))


if __name__ == "__main__":
    main()
