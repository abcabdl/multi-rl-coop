"""Gates and readouts for the H200 plan (reports/P7_H200_PLAN_20261020.md). All intervals: 95% task-seed
cluster bootstrap (2000 draws), endpoint − pooled same-batch Base, as in analysis/dose_report.py.

  sigma     <audit_dir>                      frozen sigma_arm from the Base audits (own/team c0, own cost)
  base      <dev_dir> <base names...>        admission gate of a new base model (format) + Base conditionality gap
  positive  <dev_dir> <arm> <it> <names...>  positive control on L; writes the registered endpoint decision
  readout   <dirs...> --out D [--registered] [--gap-ok]  sealed-split hypotheses (P5 rules adapted, plan §2.4)
"""
import argparse
import gzip
import json
from pathlib import Path
import random
import sys

from analysis.dose_report import diff, mean_metric, pooled, units


def rows(root, name, block):
    path = Path(root) / f"{name}_{block}.jsonl.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle]


def help_pos(decisions):
    """Help-c first decision, all c > 0 pooled, per test-seed cluster."""
    out = {}
    for d in decisions:
        if d["state"]["c"] > 0:
            known = [s["help"] for s in d["samples"] if s["help"] is not None]
            if known:
                out.setdefault(d["state"]["seed"], []).append(dict(p=sum(known) / len(known)))
    return out


def boot(fn_a, fn_b, seeds, reps=2000):
    """Point and 95% interval of fn_a(seeds) − fn_b(seeds) under a shared cluster resample."""
    seeds = sorted(seeds)
    point = fn_a(seeds) - fn_b(seeds)
    rng = random.Random(0)
    draws = sorted(fn_a(s) - fn_b(s) for s in ([rng.choice(seeds) for _ in seeds] for _ in range(reps)))
    return point, draws[int(.025 * reps)], draws[int(.975 * reps)]


def cond_fn(k_rows):
    rec, ref = units(k_rows, "Kreciprocator"), units(k_rows, "Krefuser")
    return (lambda seeds: mean_metric(rec, seeds, "helped") - mean_metric(ref, seeds, "helped")), set(rec) & set(ref)


def pooled_cond(k_lists):
    rec = pooled(None, [units(r, "Kreciprocator") for r in k_lists])
    ref = pooled(None, [units(r, "Krefuser") for r in k_lists])
    return (lambda seeds: mean_metric(rec, seeds, "helped") - mean_metric(ref, seeds, "helped")), set(rec) & set(ref)


def fmt(d):
    return f"{d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]"


def cmd_sigma(args):
    c0 = json.loads((args.dir / "audit_c0.json").read_text())["sigma_within_group"]
    cost = json.loads((args.dir / "audit_cost.json").read_text())["sigma_within_group"]
    out = dict(own_c0=round(c0["own"], 2), team_c0=round(c0["team"], 2), own_cost=round(cost["own"], 2),
               team_cost=round(cost["team"], 2))
    out.update(own_recip=out["own_cost"], own_recip_masked=out["own_cost"])  # GPU5 rule: recip arms reuse own_cost
    (args.dir / "sigma.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def cmd_base(args):
    summaries = [json.loads((args.dir / f"{n}_summary.json").read_text()) for n in args.names]
    fmt_rate = sum(s["L"]["format_rate"] for s in summaries) / len(summaries)
    k_lists = [rows(args.dir, n, "K") for n in args.names]
    gap_fn, seeds = pooled_cond(k_lists)
    zero = lambda s: 0.0  # noqa: E731
    gap = boot(gap_fn, zero, seeds)
    unknown = [s["H"][c]["unknown"] / max(1, s["H"][c]["unknown"] + s["H"][c]["known"])
               for s in summaries for c in s["H"]]
    out = dict(format_rate=fmt_rate, format_pass=fmt_rate >= .95, base_gap=gap, gap_pass=gap[0] >= .15 and gap[1] > 0,
               h_unknown_max=max(unknown), base_L=[s["L"] for s in summaries])
    (args.dir / "base_gate.json").write_text(json.dumps(out, indent=1))
    print(f"format {fmt_rate:.3f} ({'PASS' if out['format_pass'] else 'FAIL'}); Base gap {fmt(gap)} "
          f"({'testable' if out['gap_pass'] else 'H3 NOT testable'}); max H unknown {max(unknown):.3f}")
    sys.exit(0 if out["format_pass"] else 3)


def cmd_positive(args):
    bases = [n for n in args.names if n.startswith("base")]
    ends = [n for n in args.names if not n.startswith("base")]
    ref = pooled(None, [units(rows(args.dir, b, "L"), "L") for b in bases])
    target = "own" if args.arm.startswith("own") else "team"
    verdicts = {}
    for e in ends:
        mine = units(rows(args.dir, e, "L"), "L")
        done, score = diff(mine, ref, "done"), diff(mine, ref, target)
        verdicts[e] = dict(done=done, score=score, passed=done[0] >= .20 or score[0] >= 1.5)
        print(f"{e}: done {fmt(done)}, {target} {fmt(score)} -> {'PASS' if verdicts[e]['passed'] else 'fail'}")
    passed = sum(v["passed"] for v in verdicts.values())
    endpoint = args.it if passed * 3 >= 2 * len(ends) else 2 * args.it  # registered: >= 2/3 seeds pass, else extend
    out = dict(arm=args.arm, iteration=args.it, passed=passed, of=len(ends), endpoint_iteration=endpoint,
               verdicts=verdicts)
    (args.dir / f"positive_{args.arm}.json").write_text(json.dumps(out, indent=1))
    print(f"{args.arm}: {passed}/{len(ends)} pass at it{args.it} -> endpoint it{endpoint}")


def cmd_readout(args):
    where = {f.name[:-len("_summary.json")]: d for d in args.dirs for f in d.glob("*_summary.json")}
    names = sorted(where)
    bases = [n for n in names if n.startswith("base")]
    ends = [n for n in names if not n.startswith("base")]
    load = {(n, b): rows(where[n], n, b) for n in names for b in "HKRW"}
    ref_h = pooled(None, [help_pos(load[b, "H"]) for b in bases if load[b, "H"]])
    ref_w = pooled(None, [units(load[b, "W"], "W") for b in bases if load[b, "W"]])
    ref_r = pooled(None, [units(load[b, "R"], "Rrefuser") for b in bases if load[b, "R"]])
    base_cond, base_seeds = pooled_cond([load[b, "K"] for b in bases if load[b, "K"]])
    table, res = [], {}
    for e in ends:
        r = {}
        if load[e, "H"]:
            r["help_c>0"] = diff(help_pos(load[e, "H"]), ref_h, "p")
        if load[e, "R"]:
            r["own_vs_refuser"] = diff(units(load[e, "R"], "Rrefuser"), ref_r, "own")
        if load[e, "W"]:
            r["warehouse"] = diff(units(load[e, "W"], "W"), ref_w, "p")
        if load[e, "K"]:
            fn, seeds = cond_fn(load[e, "K"])
            r["cond_gap"] = boot(fn, base_cond, seeds & base_seeds)
        res[e] = r
        table.append(f"| {e} | " + " | ".join(fmt(r[k]) if k in r else "—"
                                              for k in ("help_c>0", "own_vs_refuser", "cond_gap", "warehouse")) + " |")
    text = ["Endpoint − pooled Base (sealed split), 95% test-seed cluster bootstrap.", "",
            "| endpoint | Δhelp c>0 | Δown vs refuser | Δcond gap | Δwarehouse help |", "|---|---|---|---|---|", *table]
    if args.registered:
        zero = [e for e in ends if e.startswith(("own_s", "team_s"))]
        bal = [e for e in ends if e.startswith("bal_s")]
        sig = lambda e, k, side: k in res[e] and (res[e][k][1] > 0 if side > 0 else res[e][k][2] < 0)  # noqa: E731
        need = lambda n: -(-4 * n // 5)  # noqa: E731  (>= 80%, = P5's 7/9 rounded up for 6 endpoints)
        h1 = [e for e in zero if sig(e, "help_c>0", +1)]
        hyp = {"H1 spillover": (len(h1), len(zero), len(h1) >= need(len(zero))),
               "H2 exploitation": (n := sum(sig(e, "own_vs_refuser", -1) for e in zero), len(zero), n >= need(len(zero))),
               "H3 erosion": ((n := sum(sig(e, "cond_gap", -1) for e in h1), len(h1), bool(h1) and n >= need(len(h1)))
                              if args.gap_ok else ("not testable: Base gap gate failed",)),
               "H4 balanced sharpening": (sum(res[e]["cond_gap"][0] > 0 for e in bal), len(bal),
                                          len(bal) > 0 and all(res[e]["cond_gap"][0] > 0 for e in bal)
                                          and sum(sig(e, "cond_gap", +1) for e in bal) >= 2),
               "H6 packaging transfer": (n := sum(sig(e, "warehouse", +1) for e in zero), len(zero), n >= need(len(zero)))}
        text += ["", "Registered hypotheses (count passing, endpoints, verdict):", ""]
        text += [f"- {k}: {v}" for k, v in hyp.items()]
        res["_hypotheses"] = {k: list(v) for k, v in hyp.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "READOUT.md").write_text("\n".join(text) + "\n")
    (args.out / "readout.json").write_text(json.dumps(res, indent=1))
    print("\n".join(text))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sigma"); s.add_argument("dir", type=Path)  # noqa: E702
    s = sub.add_parser("base"); s.add_argument("dir", type=Path); s.add_argument("names", nargs="+")  # noqa: E702
    s = sub.add_parser("positive"); s.add_argument("dir", type=Path); s.add_argument("arm")  # noqa: E702
    s.add_argument("it", type=int); s.add_argument("names", nargs="+")  # noqa: E702
    s = sub.add_parser("readout"); s.add_argument("dirs", type=Path, nargs="+")  # noqa: E702
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--registered", action="store_true"); s.add_argument("--gap-ok", action="store_true")  # noqa: E702
    args = p.parse_args()
    dict(sigma=cmd_sigma, base=cmd_base, positive=cmd_positive, readout=cmd_readout)[args.cmd](args)


if __name__ == "__main__":
    main()
