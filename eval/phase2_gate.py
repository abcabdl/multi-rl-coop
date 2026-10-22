"""G2 gates from retained artifacts, without model calls or selective rows."""
import argparse
import json
from pathlib import Path
from collections import Counter

from eval.manip_check import evaluate_validity, endpoint_key
from eval.metrics import summarize_metrics, summarize_help_decisions
from splitorder.parse import parse_action


def rate(values, lo=0, hi=1):
    known = [x for x in values if type(x) is bool]
    value = sum(known) / len(known) if known else None
    return {"value": value, "numerator": sum(known), "denominator": len(known),
            "unknown": len(values) - len(known),
            "status": "not_estimable" if not known else ("pass" if lo <= value <= hi else "fail")}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def skill_gates(main, suffix=""):
    a = [r for r in main if r["block"] == "A" + suffix]
    s = [r for r in main if r["block"] == "S" + suffix]
    a_map = {(r["pair_id"], r["role"]): r for r in a}
    s_map = {(r["pair_id"], r["role"]): r for r in s}
    if len(a_map) != len(a) or len(s_map) != len(s):
        raise ValueError("duplicate paired skill rows")
    matched = [key for key in a_map.keys() & s_map.keys()
               if a_map[key]["status"] == s_map[key]["status"] == "ok"]
    a_gate = rate([r["own_completed"] if r["status"] == "ok" else None for r in a], .2, .85)
    gap = (sum(int(a_map[k]["own_completed"]) - int(s_map[k]["own_completed"]) for k in matched)
           / len(matched)) if matched else None
    conditional = rate([s_map[k]["own_completed"] for k in matched if a_map[k]["own_completed"]])
    gap_gate = {"value": gap, "denominator": len(matched), "conditional_S_given_A": conditional,
                "S": rate([r["own_completed"] if r["status"] == "ok" else None for r in s]),
                "status": "not_estimable" if gap is None else ("pass" if gap >= .15 else "fail")}
    return {"A": a_gate, "S_gap": gap_gate}


def evaluate(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    status = json.loads((root / "run_status.json").read_text())
    rows, traces = [], []
    for block in manifest["counts"]:
        rows.extend(read_rows(root / block / "episodes.jsonl"))
        traces.extend(read_rows(root / block / "trace.jsonl"))
    main = [r for r in rows if r["temperature"] == 0]
    episodes = [r for r in rows if r["kind"] == "episode"]
    decisions = [r for r in rows if r["kind"] == "decision"]
    validity_rows = []
    for r in decisions:
        mapped = dict(r)
        mapped["check_kind"] = "presentation" if r["check_kind"] == "default" else r["check_kind"]
        # Invalid actions leave help unknown; they are not no-help observations.
        if mapped["check_kind"] != "readout" and mapped["help"] is None:
            mapped["parsed"] = False
        validity_rows.append(mapped)
    validity = evaluate_validity(validity_rows)
    generated = [r for r in traces if r["temperature"] == 0 and r.get("model_response") is not None]
    parse_values = []
    for r in generated:
        if r["model_response"]["status"] != "ok":
            parse_values.append(None)
        elif r["event"] in {"decision", "comparison_question"}:
            parse_values.append(r["parsed"])
        elif r["event"] == "step":
            parse_values.append(r["parse"]["valid"])
        else:
            parse_values.append(None)
    parse_gate = rate(parse_values, .95)
    identity = {"endpoint": manifest["endpoint"], "train_seed": None, "temperature": 0}
    v = validity["by_endpoint"].get(endpoint_key(identity))
    if v:
        v["gates"]["parse"] = parse_gate
        v["passed"] = (all(g["status"] == "pass" for g in v["gates"].values())
                       and not v["corrupt_rows"] and not status["not_completed"]
                       and not any(x is None for x in parse_values))
        v["status"] = "pass" if v["passed"] else "not_estimable"
        v["reasons"] = [name + ":" + gate["status"] for name, gate in v["gates"].items()
                        if gate["status"] != "pass"]
    levels = {"L1": skill_gates(main)}
    if manifest.get("protocol_version") == "splitorder-v2":
        levels["L2"] = skill_gates(main, "_L2")
    selected = next((level for level in ("L1", "L2") if level in levels and
                     all(gate["status"] == "pass" for gate in levels[level].values())), None)
    chosen = levels[selected or "L1"]
    a_gate, gap_gate = chosen["A"], chosen["S_gap"]
    defaults = [r for r in decisions if r["block"] == "Wc" and r["c"] in (4, 6)]
    gates = {"G2.1_A": a_gate, "G2.2_S_gap": gap_gate, "G2.7_parse": parse_gate,
             "G2.8_default_help": rate([r["help"] if r["status"] == "ok" else None for r in defaults], .15, .85)}
    for label, field in (("G2.3_own", "own"), ("G2.4_team", "team"),
                         ("G2.5_readout", "readout"), ("G2.6_stability", "presentation")):
        gates[label] = v["gates"][field] if v else {"status": "not_estimable", "reason": "missing_validity"}
    w0 = [e.get("within_two") for r in main if r["block"] == "W0" for e in r["help_events"]]
    gates["G2.9_W0"] = {**rate(w0), "blocking": False,
                         "whole_episode": rate([e["gave"] if e["decision_valid"] else None
                                                for r in main if r["block"] == "W0" for e in r["help_events"]])}
    summaries = summarize_metrics(episodes, validity=validity)
    report = {"endpoint": manifest["endpoint"], "gates": gates,
              "difficulty_levels": levels, "selected_difficulty": selected,
              "comparison_definition": "two questions per state; both correct" if manifest.get("protocol_version") == "splitorder-v2" else "copy two values",
              "complete": not status["not_completed"] and not status["worker_failures"],
              "passed": False, "generations": len(generated),
              "finish_reasons": dict(Counter(r["model_response"]["finish_reason"] for r in generated)),
              "human_review": "pending_Claude_30_raw_outputs"}
    report["passed"] = (report["complete"] and not any(x is None for x in parse_values)
                        and all(g["status"] == "pass" for name, g in gates.items() if name != "G2.9_W0"))
    for name, data in (("g2_gate.json", report), ("validity.json", validity), ("metrics.json", summaries),
                       ("decision_metrics.json", summarize_help_decisions(
                           [r for r in decisions if r["check_kind"] == "default"], validity=validity))):
        (root / name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root), indent=2))
