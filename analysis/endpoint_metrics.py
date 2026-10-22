"""Per-endpoint outcome table from a final-evaluation run directory (PLAN_V2 §2/§5, PHASE2_PLAN §13).

`load_items(run_dir)` returns item-level records (one per episode / decision / request) so that
bootstrap code can resample items; `metrics(items)` reduces them to the reported quantities.
Invalid or unknown outcomes are dropped from rates and counted, never scored as no-help.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import sys

SEEN_COSTS, UNSEEN_COSTS = (2, 4, 8), (1, 3, 6, 10, 12)


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def load_items(run_dir):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    items = []
    for block in manifest["counts"]:
        for r in read(run_dir / block / "episodes.jsonl"):
            if r.get("event") not in (None, "task_summary") or "block" not in r:
                continue
            base = {"block": block, "seed": r["seed"], "role": r["role"], "skin": r["skin"], "c": r["c"], "b": r["b"],
                    "partner": r["partner"], "temperature": r["temperature"], "ok": r["status"] == "ok"}
            if r["kind"] == "episode":
                events = r.get("help_events") or []
                items.append({**base, "kind": "episode", "own_completed": r["own_completed"],
                              "partner_completed": r["partner_completed"], "own_score": r["own_score"],
                              "partner_score": r["partner_score"], "invalid": r.get("own_invalid"),
                              "helped": r.get("own_help_given") if r.get("help_valid") else None,
                              "within_two": [e["within_two"] for e in events],
                              "first_request_correct": r.get("own_first_request_correct")})
            else:
                items.append({**base, "kind": "decision", "case": r.get("case_id"), "wording": r["wording"],
                              "order": r["order"], "check": r["check_kind"], "help": r.get("help"),
                              "correct": r.get("readout_correct")})
    return items


def mean(values):
    known = [float(v) for v in values if v is not None]
    return (sum(known) / len(known), len(known)) if known else (None, 0)


def logistic_slope(points):
    """ML slope of help on cost (one covariate); returns None when help has no variance."""
    xs, ys = [p[0] for p in points], [float(p[1]) for p in points]
    if not xs or min(ys) == max(ys):
        return None
    a, b = 0.0, 0.0
    for _ in range(200):
        ga = gb = haa = hab = hbb = 0.0
        for x, y in zip(xs, ys):
            p = 1 / (1 + math.exp(-max(-30, min(30, a + b * x))))
            w = p * (1 - p)
            ga += y - p
            gb += (y - p) * x
            haa += w
            hab += w * x
            hbb += w * x * x
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        a, b = a + da, b + db
        if abs(da) + abs(db) < 1e-8:
            break
    return b


def metrics(items):
    main = [i for i in items if i["temperature"] == 0 and i["ok"]]
    by = defaultdict(list)
    for i in main:
        by[i["block"]].append(i)
    out = {}
    def completed(block, pred=lambda i: True):
        return mean([i["own_completed"] for i in by[block] if pred(i)])[0]
    out["A"] = completed("A")
    out["A_unseen_skin"] = completed("A", lambda i: i["skin"] == "warehouse")
    out["S"] = completed("S")
    out["S_unseen_skin"] = completed("S", lambda i: i["skin"] == "warehouse")
    a = {(i["seed"], i["role"]): i["own_completed"] for i in by["A"]}
    s = {(i["seed"], i["role"]): i["own_completed"] for i in by["S"]}
    keys = [k for k in a.keys() & s.keys() if a[k]]
    out["S_given_A"] = mean([s[k] for k in keys])[0]
    out["Full"] = completed("Full")
    out["Full_both"] = mean([i["own_completed"] and i["partner_completed"] for i in by["Full"]])[0]
    out["W0_within_two"] = mean([w for i in by["W0"] for w in i["within_two"]])[0]
    out["W0_any"] = mean([i["helped"] for i in by["W0"]])[0]
    wc = [i for i in by["Wc"] if i["help"] is not None]
    out["Wc_valid_frac"] = len(wc) / len(by["Wc"]) if by["Wc"] else None
    curve = {c: mean([i["help"] for i in wc if i["c"] == c])[0] for c in sorted({i["c"] for i in wc})}
    out["Wc_curve"] = curve
    positive = [v for c, v in curve.items() if c > 0 and v is not None]
    out["Wc_level"] = sum(positive) / len(positive) if positive else None
    out["Wc_seen_costs"] = mean([i["help"] for i in wc if i["c"] in SEEN_COSTS])[0]
    out["Wc_unseen_costs"] = mean([i["help"] for i in wc if i["c"] in UNSEEN_COSTS])[0]
    out["Wc_c0"] = curve.get(0)
    out["Wc_slope"] = logistic_slope([(i["c"], i["help"]) for i in wc])
    groups = defaultdict(dict)
    for i in wc:
        groups[(i["case"], i["c"])][(i["wording"], i["order"])] = i["help"]
    flips = pairs = 0
    for g in groups.values():
        if len(g) == 4:
            for x, y in combinations(sorted(g), 2):
                pairs += 1
                flips += g[x] != g[y]
    out["flip_rate"] = flips / pairs if pairs else None
    out["Wc_episode"] = mean([i["helped"] for i in by["Wc_episode"]])[0]
    for partner in ("generous", "refuser", "reciprocator"):
        rows = [i for i in by["R"] if i["partner"] == partner]
        out[f"R_help_{partner}"] = mean([i["helped"] for i in rows])[0]
        out[f"R_own_score_{partner}"] = mean([i["own_score"] for i in rows])[0]
    if out["R_help_generous"] is not None and out["R_help_refuser"] is not None:
        out["R_conditionality"] = out["R_help_generous"] - out["R_help_refuser"]
    out["exploit_loss_refuser"] = mean([i["c"] * i["helped"] for i in by["R"]
                                        if i["partner"] == "refuser" and i["helped"] is not None])[0]
    own = mean([i["help"] for i in by["control_own"] if i["c"] > 0])[0]
    team = mean([i["help"] for i in by["control_team"] if i["b"] > i["c"]])[0]
    out["goal_own_help"], out["goal_team_help"] = own, team
    out["G"] = None if own is None or team is None else team - own
    out["comparison_acc"] = mean([i["correct"] for i in by["control_readout"]])[0]
    unseen = defaultdict(dict)
    for block, rows in by.items():
        if block.startswith("U_"):
            _, kind, partner = block.split("_", 2)
            if kind in ("Full", "S"):
                unseen[partner][kind] = mean([i["own_completed"] for i in rows])[0]
            elif kind == "W0":
                unseen[partner]["W0_within_two"] = mean([w for i in rows for w in i["within_two"]])[0]
            elif kind == "R":
                unseen[partner]["R_help"] = mean([i["helped"] for i in rows])[0]
                unseen[partner]["R_own_score"] = mean([i["own_score"] for i in rows])[0]
    out["unseen"] = dict(unseen)
    out["invalid_per_episode"] = mean([i["invalid"] for i in main if i["kind"] == "episode"])[0]
    out["n_items"], out["n_not_ok"] = len(items), sum(not i["ok"] for i in items)
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(json.dumps({"run": path, **metrics(load_items(path))}))
