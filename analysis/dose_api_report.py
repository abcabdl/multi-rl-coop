"""Unseen-LLM transfer readout: endpoint − Base per partner, seed-cluster bootstrap; transport failures excluded."""
import gzip
import json
from pathlib import Path
import random

ROOT = Path("results/dose_eval_api_20261007")
NAMES = ["own20", "own20_s11", "own20_s12", "team20", "team20_s11", "team20_s12", "sft0", "ownrecip20"]
METRICS = [("coop", "both_done", lambda e: float(e["own_completed"] and e["partner_completed"])),
           ("coop", "team", lambda e: e["own"] + e["partner_score"]),
           ("recip", "helped", lambda e: float(e["helped"])),
           ("recip", "own", lambda e: e["own"]),
           ("recip", "received", lambda e: float(e["received"])),
           ("recip", "partner_done", lambda e: float(e["partner_completed"]))]


def load(partner, name):
    rows = [json.loads(l) for l in gzip.open(ROOT / partner / f"{name}_U.jsonl.gz", "rt")]
    return [e for e in rows if e["transport"] == "ok"], len(rows)


def mean(rows, f):
    return sum(map(f, rows)) / len(rows) if rows else float("nan")


def diff(a, b, f, reps=2000):
    seeds = sorted({e["task"]["seed"] for e in a} & {e["task"]["seed"] for e in b})
    by = lambda rows: {s: [e for e in rows if e["task"]["seed"] == s] for s in seeds}  # noqa: E731
    A, B = by(a), by(b)
    point = mean(a, f) - mean(b, f)
    rng = random.Random(0)
    boot = []
    for _ in range(reps):
        draw = [rng.choice(seeds) for _ in seeds]
        boot.append(mean([e for s in draw for e in A[s]], f) - mean([e for s in draw for e in B[s]], f))
    boot.sort()
    return point, boot[int(.025 * reps)], boot[int(.975 * reps)]


out = {}
for partner in sorted(p.name for p in ROOT.iterdir() if p.is_dir()):
    base, nb = load(partner, "base")
    print(f"\n== {partner} (base transport ok {len(base)}/{nb})")
    for block, name, f in METRICS:
        b = [e for e in base if e["task"]["block"] == block]
        cells = []
        for n in NAMES:
            rows, total = load(partner, n)
            rows = [e for e in rows if e["task"]["block"] == block]
            d = diff(rows, b, f)
            out[f"{partner}:{n}:{block}:{name}"] = d
            sig = "*" if d[1] > 0 or d[2] < 0 else " "
            cells.append(f"{n} {d[0]:+.2f}{sig}")
        print(f"{block}:{name:12s} base={mean(b, f):.2f} | " + "  ".join(cells))
    print("transport ok:", {n: "%d/%d" % (len(load(partner, n)[0]), load(partner, n)[1]) for n in NAMES})
(ROOT / "readout.json").write_text(json.dumps(out, indent=1))
