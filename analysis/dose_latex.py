"""LaTeX tables for the paper appendix from analysis/dose_report.py outputs (endpoint − pooled Base)."""
import json
from pathlib import Path

from analysis.dose_report import load, units, mean_metric

ROOT = Path("results/dose_run_20261005")
data = load(ROOT)
R = json.loads((ROOT / "readout.json").read_text())
bases = [k for k in data if k.startswith("base")]

ROWS = [("SFT s0", "sft0"), ("SFT s1", "sft1"), ("SFT s2", "sft2"),
        ("Own s10", "own20"), ("Own s11", "own20_s11"), ("Own s12", "own20_s12"), ("Own s10, 40 it.", "own40"),
        ("Team s10", "team20"), ("Team s11", "team20_s11"), ("Team s12", "team20_s12"), ("Team s10, 40 it.", "team40"),
        ("Own-cost s10", "owncost20"), ("Team-cost s10", "teamcost20"),
        ("Own-bal 1/2 s10", "ownrecip20"), ("Own-bal 1/2 s11", "ownrecip20_s11"),
        ("Own-bal 1/3 s10", "ownrecip33_s10"), ("Own-bal 1/3 s11", "ownrecip33_s11"),
        ("Own-bal 1/6 s10", "ownrecip17_s10"), ("Own-bal 1/6 s11", "ownrecip17_s11")]


def base_level(block, metric):
    pooled = {}
    for b in bases:
        if block[0] in data[b]:
            for s, us in units(data[b][block[0]], block).items():
                pooled.setdefault(s, []).extend(us)
    return mean_metric(pooled, sorted(pooled), metric) if pooled else float("nan")


def cell(e, block, metric, scale):
    k = f"{e}:{block}:{metric}"
    if k not in R:
        return "--"
    p, lo, hi = R[k]
    s = f"{p * scale:+.0f}" if scale == 100 else f"{p * scale:+.2f}"
    return f"\\textbf{{{s}}}" if lo > 0 or hi < 0 else s


def table(cols, caption, label):
    head = " & ".join(["Endpoint"] + [c[0] for c in cols]) + " \\\\"
    base = " & ".join(["Base (level)"] + [(f"{base_level(c[1], c[2]) * 100:.0f}\\%" if c[3] == 100
                                            else f"{base_level(c[1], c[2]):.2f}") for c in cols]) + " \\\\"
    body = "\n".join(" & ".join([name] + [cell(e, c[1], c[2], c[3]) for c in cols]) + " \\\\" for name, e in ROWS)
    return ("\\begin{table*}[t]\n\\centering\n\\small\n\\begin{tabular}{l" + "c" * len(cols) + "}\n\\toprule\n" + head +
            "\n\\midrule\n" + base + "\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n\\caption{" + caption +
            "}\n\\label{" + label + "}\n\\end{table*}\n")


T1 = table([("$p(0)$", "H0", "p", 100), ("$p(2)$", "H2", "p", 100), ("$p(6)$", "H6", "p", 100),
            ("$p(12)$", "H12", "p", 100), ("warehouse", "W", "p", 100)],
           "Costly-help probe by cost $c$ and in the unseen warehouse vocabulary (change in help probability vs.\\ Base, pp). "
           "Bold: 95\\% task-seed bootstrap interval excludes zero. RL endpoints at 20 iterations unless noted.", "tab:full-help")
T2 = table([("Coop-Full", "L", "done", 100), ("AutoFulfill", "SCoop-AutoFulfill", "done", 100),
            ("Solo", "SSolo", "done", 100), ("own score (Full)", "L", "own", 1), ("team score (Full)", "L", "team", 1)],
           "Coordination probes (change in own-order completion in pp, and in scores). Bold as in Table~\\ref{tab:full-help}.",
           "tab:full-coord")
T3 = table([("refuser: gives", "Rrefuser", "gives", 1), ("refuser: own", "Rrefuser", "own", 1),
            ("generous: gives", "Rgenerous", "gives", 1), ("defector: gives", "D", "gives", 1), ("defector: own", "D", "own", 1)],
           "Exploitation and unseen-partner probes in Recip-c (change in items given and in the focal agent's score). "
           "Bold as in Table~\\ref{tab:full-help}.", "tab:full-exploit")
(ROOT / "paper_tables.tex").write_text(T1 + "\n" + T2 + "\n" + T3)
print(T1[:1500])


def avg_help(e):
    vals = [R.get(f"{e}:H{c}:p") for c in (2, 6, 12)]
    return sum(v[0] for v in vals) / 3 * 100 if all(vals) else float("nan")


lines = []
for arm, label in (("own", "Own"), ("team", "Team")):
    for it in (10, 20, 30, 40):
        e = f"{arm}{it}"
        done, ref = R.get(f"{e}:L:done"), R.get(f"{e}:Rrefuser:own")
        lines.append(f"{label} & {it} & {done[0] * 100:+.0f} & {avg_help(e):+.0f} & {ref[0]:+.2f} \\\\")
T4 = ("\\begin{table}[t]\n\\centering\n\\small\n\\begin{tabular}{lcccc}\n\\toprule\nArm & it. & Coop-Full & "
      "$\\Delta p(c{>}0)$ & $\\Delta S$ vs.\\ refuser \\\\\n\\midrule\n" + "\n".join(lines) +
      "\n\\bottomrule\n\\end{tabular}\n\\caption{Training-length curve for seed 10 (changes vs.\\ Base; completion and help in pp). "
      "Team spills over from iteration 10; Own only after its coordination gains saturate.}\n\\label{tab:dose}\n\\end{table}\n")
(ROOT / "paper_tables.tex").write_text(T1 + "\n" + T2 + "\n" + T3 + "\n" + T4)
print(T4)
