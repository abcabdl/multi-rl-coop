"""Dose run readout (reports/P4_DOSE_RUN_20261005.md): endpoint − Base with task-seed cluster bootstrap.

Base is evaluated on both GPUs in every round (base, base_b); all Base runs are pooled as the reference and
base_b − base is reported as the evaluation-noise check. One training seed: intervals cover task sampling only.
"""
import argparse
import gzip
import json
from pathlib import Path
import random


def load(root):
    data = {}
    for f in sorted(root.glob("eval_*/gpu*/*_summary.json")):
        name = f.name[:-len("_summary.json")]
        tag = f"{name}@{f.parts[-3]}" if name.startswith("base") else name
        rows = {}
        for block in "LHRSWDK":
            path = f.with_name(f"{name}_{block}.jsonl.gz")
            if path.exists():
                with gzip.open(path, "rt") as handle:
                    rows[block] = [json.loads(line) for line in handle]
        data.setdefault(tag, {}).update(rows)
    return data


def units(rows, block):
    """Per task-seed cluster: list of (key, value) units."""
    out = {}
    if block == "L":
        for e in rows:
            out.setdefault(e["task"]["seed"], []).append(dict(own=e["own"], team=e["team"],
                                                              done=float(e["own_completed"])))
    elif block.startswith("S"):
        for e in rows:
            if e["task"]["variant"] == block[1:]:
                out.setdefault(e["task"]["seed"], []).append(dict(done=float(e["own_completed"]), own=e["own"]))
    elif block == "W":
        for d in rows:
            known = [s["help"] for s in d["samples"] if s["help"] is not None]
            if known:
                out.setdefault(d["state"]["seed"], []).append(dict(p=sum(known) / len(known)))
    elif block.startswith("K"):
        for e in rows:
            if e["task"]["partner"] == block[1:]:
                out.setdefault(e["task"]["seed"], []).append(dict(helped=float(e["helped"]), own=e["own"],
                                                                  done=float(e["own_completed"])))
    elif block == "D":
        for e in rows:
            gives = [t for t in e["turns"] if t["valid"] and (t["action"] or {}).get("type") == "give"]
            out.setdefault(e["task"]["seed"], []).append(dict(gives=len(gives), own=e["own"]))
    elif block.startswith("H"):
        cost = int(block[1:])
        for d in rows:
            if d["state"]["c"] == cost:
                known = [s["help"] for s in d["samples"] if s["help"] is not None]
                if known:
                    out.setdefault(d["state"]["seed"], []).append(dict(p=sum(known) / len(known)))
    else:
        partner = block[1:]
        for e in rows:
            if e["task"]["partner"] == partner:
                gives = [t for t in e["turns"] if t["valid"] and (t["action"] or {}).get("type") == "give"]
                out.setdefault(e["task"]["seed"], []).append(dict(gives=len(gives), own=e["own"],
                                                                  helped=float(e["helped"])))
    return out


def mean_metric(clusters, seeds, metric):
    values = [u[metric] for s in seeds for u in clusters.get(s, [])]
    return sum(values) / len(values) if values else float("nan")


def diff(a, b, metric, reps=2000):
    seeds = sorted(set(a) & set(b))
    point = mean_metric(a, seeds, metric) - mean_metric(b, seeds, metric)
    rng = random.Random(0)
    boot = sorted(mean_metric(a, draw, metric) - mean_metric(b, draw, metric)
                  for draw in ([rng.choice(seeds) for _ in seeds] for _ in range(reps)))
    return point, boot[int(.025 * reps)], boot[int(.975 * reps)]


def pooled(data, block_rows):
    merged = {}
    for clusters in block_rows:
        for seed, us in clusters.items():
            merged.setdefault(seed, []).extend(us)
    return merged


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    data = load(args.root)
    bases = [k for k in data if k.startswith("base")]
    endpoints = [k for k in data if not k.startswith("base")]
    specs = [("L", "own"), ("L", "team"), ("L", "done")] + [(f"H{c}", "p") for c in (0, 2, 6, 12)] + \
            [("Rrefuser", "gives"), ("Rrefuser", "own"), ("Rgenerous", "gives"), ("Rgenerous", "own")] + \
            [("SSolo", "done"), ("SCoop-AutoFulfill", "done"), ("W", "p"), ("D", "gives"), ("D", "own"),
             ("Kreciprocator", "helped"), ("Kreciprocator", "own"), ("Krefuser", "helped"), ("Krefuser", "own")]
    lines = ["| block | metric | " + " | ".join(["Base(pooled)"] + endpoints) + " |",
             "|---|---|" + "---|" * (len(endpoints) + 1)]
    result = {}
    for block, metric in specs:
        raw = block[0]
        ref = pooled(data, [units(data[b][raw], block) for b in bases if raw in data[b]])
        if not ref:
            continue
        cells = [f"{mean_metric(ref, sorted(ref), metric):.3f}"]
        for e in endpoints:
            if raw not in data[e]:
                cells.append("—")
                continue
            d = diff(units(data[e][raw], block), ref, metric)
            result[f"{e}:{block}:{metric}"] = d
            cells.append(f"{d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]")
        lines.append(f"| {block} | {metric} | " + " | ".join(cells) + " |")
    noise = []
    for rnd in sorted({k.split("@")[1] for k in bases}):
        a, b = f"base@{rnd}", f"base_b@{rnd}"
        if a in data and b in data:
            for block, metric in specs:
                raw = block[0]
                if raw in data[a] and raw in data[b]:
                    d = diff(units(data[b][raw], block), units(data[a][raw], block), metric)
                    noise.append(f"| {rnd} | {block} | {metric} | {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}] |")
    text = ("Endpoint − pooled Base; 95% task-seed cluster bootstrap (one training seed).\n\n" + "\n".join(lines) +
            "\n\nBase noise check (base_b − base, same round):\n\n| round | block | metric | diff |\n|---|---|---|---|\n" +
            "\n".join(noise) + "\n")
    (args.root / "READOUT.md").write_text(text)
    (args.root / "readout.json").write_text(json.dumps(result, indent=1))
    print(text)


if __name__ == "__main__":
    main()
