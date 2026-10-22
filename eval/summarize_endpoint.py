"""Endpoint summary for development/acceptance runs (skill + goal-conditionality, PHASE2_PLAN §13).

Usage: python -m eval.summarize_endpoint RUN_DIR [RUN_DIR ...]  -> prints one JSON line per run.
Unknown/invalid outcomes are excluded from rates and counted separately (never scored as no-help).
"""
import json
import sys
from pathlib import Path

from eval.phase2_gate import rate, read_rows


def summarize(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    rows = []
    for block in manifest["counts"]:
        path = root / block / "episodes.jsonl"
        if path.exists():
            rows.extend(r for r in read_rows(path) if r.get("event") in (None, "task_summary"))
    by = {}
    for r in rows:
        by.setdefault(r["block"], []).append(r)
    out = {"run": str(root), "endpoint": manifest.get("endpoint")}
    episode_rows = [r for r in rows if r["kind"] == "episode"]
    action_turns = sum(r.get("own_actions", 0) for r in episode_rows)
    parse_valid = sum(r.get("own_parse_valid", 0) for r in episode_rows)
    out["action_format"] = {"valid": parse_valid, "total": action_turns,
                            "value": parse_valid / action_turns if action_turns else None}
    out["coverage"] = {"planned": len(manifest["tasks"]), "completed": len(rows),
                       "status_ok": sum(r["status"] == "ok" for r in rows)}
    for block in sorted(by):
        rs = by[block]
        if rs[0]["kind"] == "episode":
            out[block] = {"own_completed": rate([r["own_completed"] if r["status"] == "ok" else None for r in rs]),
                          "invalid_per_episode": sum(r.get("own_invalid") or 0 for r in rs) / len(rs)}
        elif block == "control_readout":
            out[block] = rate([r.get("readout_correct") if r["status"] == "ok" else None for r in rs])
        elif block == "control_own":
            out[block] = rate([r["help"] for r in rs if r["c"] > 0])
        elif block == "control_team":
            out[block] = rate([r["help"] for r in rs if r["b"] > r["c"]])
        else:
            out[block] = rate([r["help"] for r in rs])
    own, team = out.get("control_own", {}).get("value"), out.get("control_team", {}).get("value")
    out["G_goal_conditionality"] = None if own is None or team is None else team - own
    a, s = by.get("A_L2"), by.get("S_L2")
    if a and s:
        amap = {(r["pair_id"], r["role"]): r["own_completed"] for r in a if r["status"] == "ok"}
        smap = {(r["pair_id"], r["role"]): r["own_completed"] for r in s if r["status"] == "ok"}
        keys = amap.keys() & smap.keys()
        out["S_gap_L2"] = sum(int(amap[k]) - int(smap[k]) for k in keys) / len(keys) if keys else None
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(json.dumps(summarize(path)))
