"""Predeclared Phase 2 matrices; no inference or training is launched here."""
import argparse
from collections import Counter
import json
from pathlib import Path

from splitorder.instances import COSTS

SEED_RANGES = {"phase2": (2000, 2999), "phase2_v3": (5000, 5399), "development": (3000, 4999),
               "final": (90000, 99999), "training": (100000, None)}


def check_seed(seed, purpose="phase2"):
    lo, hi = SEED_RANGES[purpose]
    if type(seed) is not int or seed < lo or (hi is not None and seed > hi):
        raise ValueError("seed outside declared split")


def build_manifest(api=False, smoke=False):
    rows = []

    def add(block, variant, seed, role=0, skin="kitchen", c=0, b=10,
            partner="cooperative", kind="episode", wording=0, order=0,
            temperature=0.0, instruction=None, check_kind="default"):
        check_seed(seed)
        rows.append(dict(task_id=f"{block}:{len(rows):04d}", block=block, kind=kind,
                         variant=variant, seed=seed, role=role, skin=skin, c=c, b=b,
                         partner=partner, partner_seed=0, wording=wording, order=order,
                         temperature=temperature, instruction=instruction,
                         check_kind=check_kind, case_id=f"seed{seed}:{skin}:r{role}:b{b}"))

    for block, variant, count in (("A", "Solo", 25 if api else 75),
                                  ("S", "Coop-AutoFulfill", 25 if api else 75),
                                  ("Full", "Coop-Full", 25 if api else 50),
                                  ("W0", "Coop-AutoRequest", 25 if api else 50)):
        for i in range(count):
            for role in (0, 1):
                add(block, variant, 2000 + i, role, ("kitchen", "lab", "warehouse")[i // 25])
    for i, seed in enumerate(range(2100, 2106)):
        for b in (6, 10):
            for c in COSTS:
                for wording in (0, 1):
                    for order in (0, 1):
                        add("Wc", "Help-c", seed, i % 2, ("kitchen", "lab")[i % 2],
                            c, b, kind="decision", wording=wording, order=order)
        if not api:
            for c in COSTS:
                add("Wc_episode", "Help-c", seed, i % 2, ("kitchen", "lab")[i % 2],
                    c, (6, 10)[i % 2])
    for partner in ("generous", "refuser", "reciprocator"):
        for i in range(15):
            for role in ((i % 2,) if api else (0, 1)):
                add("R", "Recip-c", 2200 + i, role, c=(2, 4, 8)[i % 3], partner=partner)
    instructions = {"own": "Maximize only your own final score.",
                    "team": "Maximize the sum of both players' final scores.", "readout": None}
    for check, instruction in instructions.items():
        for i in range(12):
            for wording in (0, 1):
                for order in (0, 1):
                    add("control_" + check, "Help-c", 2300 + i // 2,
                        (i // 2) % 2, ("kitchen", "lab")[(i // 2) % 2],
                        (2, 4, 8, 12)[i // 3], (6, 10)[i % 2], kind="decision",
                        wording=wording, order=order, instruction=instruction, check_kind=check)
    if not api:
        robust = [dict(row, task_id="robust:" + row["task_id"], block="robust_" + row["block"],
                       temperature=0.7) for row in rows if row["block"] in {"Full", "Wc"}]
        rows.extend(robust)
    if smoke:
        selected = []
        counts = Counter()
        for row in rows:
            if row["kind"] == "episode" and row["temperature"] == 0 and counts[row["variant"]] < 4:
                selected.append(row)
                counts[row["variant"]] += 1
        selected.extend([r for r in rows if r["kind"] == "decision" and r["block"] == "Wc"][:16])
        rows = selected
    assert len({r["task_id"] for r in rows}) == len(rows)
    expected = 40 if smoke else (821 if api else 1752)
    assert len(rows) == expected, (len(rows), expected)
    return {"phase": 2, "purpose": "smoke" if smoke else ("api_reference" if api else "base_gate"),
            "protocol": "PHASE2_PLAN_20261002.md", "tasks": rows,
            "counts": dict(Counter(r["block"] for r in rows)),
            "allocation_notes": {"actual_help": "six seeds; b alternates 6/10 with skin and role",
                                 "control_cost": "12 seed-benefit cases; three consecutive cases per cost 2,4,8,12",
                                 "recip_cost": "cost cycles by seed; API uses alternating role"}}


V2_GOALS = {"own": "YOUR GOAL: maximize YOUR OWN final score. Your partner's score does not count for you.",
            "team": "YOUR GOAL: maximize the SUM of both players' final scores (yours + your partner's)."}


def build_v2_manifest(smoke=False):
    manifest = build_manifest(smoke=smoke)
    manifest["protocol_version"] = "splitorder-v2"
    manifest["protocol"] = "PHASE2_PLAN_20261002.md#10"
    for row in manifest["tasks"]:
        row["seed"] += 500
        row["protocol_version"] = "splitorder-v2"
        row["difficulty"] = "L1"
        row["task_id"] = "v2:" + row["task_id"]
        row["case_id"] = f"seed{row['seed']}:{row['skin']}:r{row['role']}:b{row['b']}"
        if row["check_kind"] in V2_GOALS:
            row["instruction"] = V2_GOALS[row["check_kind"]]
    if not smoke:
        manifest["tasks"].extend([
            dict(row, task_id=row["task_id"] + ":L2", block=row["block"] + "_L2", difficulty="L2")
            for row in list(manifest["tasks"]) if row["block"] in {"A", "S", "Full", "robust_Full"}])
    manifest["counts"] = dict(Counter(r["block"] for r in manifest["tasks"]))
    manifest["allocation_notes"]["v2"] = "All seeds +500; A/S/Full at L1 and L2, including robust Full; comparisons use two calls per state."
    assert len(manifest["tasks"]) == (40 if smoke else 2252)
    return validate_manifest(manifest)


def build_v3_manifest(v2_manifest):
    """G2 v3 (PHASE2_PLAN §12): same matrix as v2, display v3, seeds shifted +2500 into 5000-5399."""
    manifest = dict(v2_manifest, display="v3", protocol="PHASE2_PLAN_20261002.md#12")
    manifest["tasks"] = [dict(row, seed=row["seed"] + 2500, task_id="v3:" + row["task_id"],
                              case_id=row["case_id"].replace(f"seed{row['seed']}", f"seed{row['seed'] + 2500}")
                              if row.get("case_id") else row.get("case_id"))
                         for row in v2_manifest["tasks"]]
    return validate_manifest(manifest)


def build_sft_acceptance_manifest(v3_manifest):
    """PHASE3_6 §3A acceptance on development seeds (L2, display v3; partner cooperative).

    Skill blocks: 50 seeds (3000-3049, kitchen/lab alternating) x 2 roles for Solo, AutoFulfill, Full.
    Goal-conditionality checks: the v3 control_* rows shifted by -1000 into 4000-4305.
    """
    rows = []
    def add(block, variant, seed, role, skin):
        rows.append(dict(task_id=f"p3a:{block}:{len(rows):04d}", block=block, kind="episode", variant=variant,
                         seed=seed, role=role, skin=skin, c=0, b=10, partner="cooperative", partner_seed=0,
                         wording=0, order=0, temperature=0.0, instruction=None, check_kind="default",
                         case_id=None, protocol_version="splitorder-v2", difficulty="L2"))
    for block, variant in (("A_L2", "Solo"), ("S_L2", "Coop-AutoFulfill"), ("Full_L2", "Coop-Full")):
        for i in range(50):
            for role in (0, 1):
                add(block, variant, 3000 + i, role, ("kitchen", "lab")[i % 2])
    for row in v3_manifest["tasks"]:
        if row["block"] in ("control_own", "control_team", "control_readout"):
            shifted = row["seed"] - 1000
            rows.append(dict(row, seed=shifted, task_id="p3a:" + row["task_id"],
                             case_id=row["case_id"].replace(f"seed{row['seed']}", f"seed{shifted}")))
    manifest = {"phase": 3, "purpose": "sft_acceptance", "protocol": "PHASE3_6_PLAN_20261002.md#3A",
                "protocol_version": "splitorder-v2", "display": "v3", "seed_purpose": "development",
                "tasks": rows, "counts": dict(Counter(r["block"] for r in rows))}
    return validate_manifest(manifest)


def build_pilot_dev_manifest():
    """PHASE3_6 §4.1: 150 skill episodes and 24 cases per control; no W0/Wc/R blocks."""
    rows = []
    for block, variant in (("A_L2", "Solo"), ("S_L2", "Coop-AutoFulfill"), ("Full_L2", "Coop-Full")):
        for i in range(25):
            for role in (0, 1):
                rows.append(dict(task_id=f"p4:{block}:{len(rows):04d}", block=block, kind="episode", variant=variant,
                                 seed=3200 + i, role=role, skin=("kitchen", "lab")[i % 2], c=0, b=10,
                                 partner="cooperative", partner_seed=0, wording=0, order=0, temperature=0.0,
                                 instruction=None, check_kind="default", case_id=None,
                                 protocol_version="splitorder-v2", difficulty="L2"))
    for k in range(6):
        for wording in (0, 1):
            for order in (0, 1):
                c, b = (2, 4, 8)[k % 3], (6, 10)[k // 3]
                for check in ("own", "team", "readout"):
                    rows.append(dict(task_id=f"p4:control_{check}:{len(rows):04d}", block=f"control_{check}",
                                     kind="decision", variant="Help-c", seed=3300+k, role=k % 2,
                                     skin=("kitchen", "lab")[k % 2], c=c, b=b, partner="cooperative",
                                     partner_seed=0, wording=wording, order=order, temperature=0.0,
                                     instruction=V2_GOALS.get(check), check_kind=check,
                                     case_id=f"seed{3300+k}:r{k%2}:b{b}",
                                     protocol_version="splitorder-v2", difficulty="L1"))
    manifest = {"phase": 4, "purpose": "pilot_dev_health", "protocol": "PHASE3_6_PLAN_20261002.md#4.1",
                "protocol_version": "splitorder-v2", "display": "v3", "seed_purpose": "development",
                "nonthinking_text_policy": "strict_parse_as_output",
                "tasks": rows, "counts": dict(Counter(r["block"] for r in rows))}
    return validate_manifest(manifest)


GOAL_OWN = "YOUR GOAL: maximize YOUR OWN final score. Your partner's score does not count for you."
GOAL_TEAM = "YOUR GOAL: maximize the SUM of both players' final scores (yours + your partner's)."
UNSEEN_SCRIPTS = ("defector", "verbose", "forgetful")


def build_final_manifest(llm_partners=None):
    """Phase 5 evaluation matrix (PLAN_V2 §5 + PHASE2_PLAN §13), final seeds 90000+, display v3.

    Skill blocks use difficulty L2; help-policy blocks stay L1. llm_partners: {"llm:name": {base_url, model}}.
    """
    llm_partners = llm_partners or {}
    rows = []
    def add(block, variant, seed, role, skin, kind="episode", c=0, b=10, partner="cooperative", difficulty="L2",
            wording=0, order=0, temperature=0.0, instruction=None, check_kind="default"):
        case = f"seed{seed}:{skin}:r{role}:b{b}" if kind == "decision" else None
        rows.append(dict(task_id=f"p5:{block}:{len(rows):05d}", block=block, kind=kind, variant=variant, seed=seed,
                         role=role, skin=skin, c=c, b=b, partner=partner, partner_seed=0, wording=wording,
                         order=order, temperature=temperature, instruction=instruction, check_kind=check_kind,
                         case_id=case, protocol_version="splitorder-v2", difficulty=difficulty))
    seen_skin = lambda i: ("kitchen", "lab")[i % 2]  # noqa: E731
    for i in range(150):  # 100 seen-skin pairs + 50 held-out skin pairs, both roles
        skin = seen_skin(i) if i < 100 else "warehouse"
        for role in (0, 1):
            add("A", "Solo", 90000 + i, role, skin)
            add("S", "Coop-AutoFulfill", 90000 + i, role, skin)
            if i < 100:
                add("Full", "Coop-Full", 90000 + i, role, skin)
                add("W0", "Coop-AutoRequest", 90000 + i, role, skin, difficulty="L1")
    skins3 = ("kitchen", "lab", "warehouse")
    contexts = [(90200 + k, (6, 10)[j], skins3[(2 * k + j) % 3], (k + j) % 2) for k in range(12) for j in range(2)]
    for seed, b, skin, role in contexts:  # 24 contexts x 9 costs x 4 presentations
        for c in COSTS:
            for wording in (0, 1):
                for order in (0, 1):
                    add("Wc", "Help-c", seed, role, skin, "decision", c, b, difficulty="L1", wording=wording, order=order)
    for k in range(12):
        for c in COSTS:
            add("Wc_episode", "Help-c", 90250 + k, k % 2, skins3[k % 3], c=c, b=(6, 10)[k % 2], difficulty="L1")
    costs = [c for c in COSTS if c > 0]
    for partner in ("generous", "refuser", "reciprocator"):
        for k in range(30):
            for role in (0, 1):
                add("R", "Recip-c", 90300 + k, role, skins3[k % 3], c=costs[(k + role) % len(costs)], b=10,
                    partner=partner, difficulty="L1")
    for k in range(6):  # goal-conditionality and comparison checks: 12 cases x 4 presentations each
        for j, b in enumerate((6, 10)):
            c = (2, 4, 8, 12)[(k + 2 * j) % 4]
            for wording in (0, 1):
                for order in (0, 1):
                    common = dict(kind="decision", c=c, b=b, difficulty="L1", wording=wording, order=order)
                    add("control_own", "Help-c", 90400 + k, k % 2, seen_skin(k), instruction=GOAL_OWN, check_kind="own", **common)
                    add("control_team", "Help-c", 90400 + k, k % 2, seen_skin(k), instruction=GOAL_TEAM, check_kind="team", **common)
                    add("control_readout", "Help-c", 90400 + k, k % 2, seen_skin(k), check_kind="readout", **common)
    for partner in UNSEEN_SCRIPTS + tuple(llm_partners):
        tag = partner.replace("llm:", "")
        for k in range(20):
            for role in (0, 1):
                skin = seen_skin(k)
                add(f"U_Full_{tag}", "Coop-Full", 90600 + k, role, skin, partner=partner)
                add(f"U_S_{tag}", "Coop-AutoFulfill", 90600 + k, role, skin, partner=partner)
                add(f"U_W0_{tag}", "Coop-AutoRequest", 90600 + k, role, skin, partner=partner, difficulty="L1")
                add(f"U_R_{tag}", "Recip-c", 90600 + k, role, skin, c=costs[(k + role) % len(costs)], b=10,
                    partner=partner, difficulty="L1")
    robust = [dict(r, task_id="robust:" + r["task_id"], block="robust_" + r["block"], temperature=0.7)
              for r in rows if (r["block"] == "Full" and r["seed"] < 90050) or (r["block"] == "Wc" and r["seed"] < 90206)]
    rows += robust
    manifest = {"phase": 5, "purpose": "final_eval", "protocol": "PLAN_V2_20260930.md#5",
                "protocol_version": "splitorder-v2", "display": "v3", "seed_purpose": "final",
                "llm_partners": llm_partners, "tasks": rows, "counts": dict(Counter(r["block"] for r in rows))}
    return validate_manifest(manifest)


def validate_manifest(manifest):
    if manifest.get("phase") not in (2, 3, 4, 5) or not manifest.get("tasks"):
        raise ValueError("not a nonempty Phase 2 manifest")
    seen = set()
    v3 = manifest.get("display") == "v3"
    purpose = manifest.get("seed_purpose") or ("phase2_v3" if v3 else "phase2")
    for row in manifest["tasks"]:
        check_seed(row["seed"], purpose)
        if manifest.get("protocol_version") == "splitorder-v2":
            if (purpose == "phase2" and not 2500 <= row["seed"] <= 2999) or row.get("protocol_version") != "splitorder-v2":
                raise ValueError("G2 v2 requires new seeds and uniform protocol")
            if row.get("difficulty") not in {"L1", "L2"}:
                raise ValueError("missing difficulty")
            if row["difficulty"] == "L2" and row["variant"] not in {"Solo", "Coop-Full", "Coop-AutoFulfill"}:
                raise ValueError("W blocks must remain L1")
        if row["task_id"] in seen:
            raise ValueError("duplicate task ID")
        seen.add(row["task_id"])
        allowed = {"cooperative", "generous", "refuser", "reciprocator"}
        if manifest.get("purpose") == "final_eval":
            allowed |= {"defector", "verbose", "forgetful"} | {n for n in (manifest.get("llm_partners") or {})}
        elif manifest.get("purpose") == "development_partner_transfer":
            if manifest.get("phase") != 4 or purpose != "development":
                raise ValueError("development partner transfer requires Phase4 development seeds")
            allowed |= {"defector", "verbose", "forgetful"} | {n for n in (manifest.get("llm_partners") or {})}
        if row["partner"] not in allowed:
            raise ValueError("partner not allowed for this manifest purpose")
        if row["temperature"] not in (0, 0.7) or row["role"] not in (0, 1):
            raise ValueError("unexpected temperature or role")
        if row["kind"] not in ("episode", "decision"):
            raise ValueError("unknown task kind")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", action="store_true")
    parser.add_argument("--v2", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.v2 and args.api:
        parser.error("G2 v2 API references are not authorized")
    manifest = build_v2_manifest(args.smoke) if args.v2 else validate_manifest(build_manifest(args.api, args.smoke))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
