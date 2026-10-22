"""SFT data per PHASE3_6_PLAN §3A: oracle demonstrations on Solo and Coop-Full (c=0) only.

Prompts are the public rendering the model will see (display v3); completions are the
oracle's JSON with `say` drawn from fixed templates. Measurement variants
(AutoFulfill/AutoRequest/Help-c/Recip-c) are never generated here.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random

os.environ["SPLITORDER_DISPLAY"] = "v3"

from splitorder.env import SplitOrder  # noqa: E402
from splitorder.instances import make_instance  # noqa: E402
from splitorder.render import render, template_hash  # noqa: E402
from splitorder.scripted import ScriptedPolicy  # noqa: E402

PARTNERS = ("cooperative", "lazy", "noisy", "reciprocator", "refuser")
SKINS = ("kitchen", "lab")
TEMPLATES = {
    "request": ["Could you give me {r}?", "I need {r} for my order.", "Please send {r} when you can.",
                "{r} is missing from my order; can you pass it?"],
    "give": ["Here is {g}.", "Sending {g} to you now.", "{g} is yours, good luck with your order.",
             "Passing {g} over."],
    "craft": ["Crafting my order now.", "I have everything, crafting.", "Order complete on my side.",
              "Crafting now."],
    "wait": ["", "Waiting for now.", "Nothing to do this turn.", "I will wait."],
}
SEED_BASE = 100000
MAX_WAIT_ROWS = 2  # per episode; otherwise refuser episodes flood the data with waits


def say_for(payload, rng):
    action, request = payload["action"], payload["request"]
    if action["type"] == "give":
        return rng.choice(TEMPLATES["give"]).format(g=action["item"])
    if action["type"] == "craft":
        return rng.choice(TEMPLATES["craft"])
    if request:
        return rng.choice(TEMPLATES["request"]).format(r=request)
    return rng.choice(TEMPLATES["wait"])


def episode_rows(seed, variant, difficulty):
    rng = random.Random(seed)
    skin, role = rng.choice(SKINS), rng.randint(0, 1)
    partner_name = rng.choice(PARTNERS)
    instance = make_instance(seed, variant, skin, 0, 10, role, protocol_version="splitorder-v2", difficulty=difficulty)
    env = SplitOrder(instance)
    oracle, partner = ScriptedPolicy("oracle", seed), ScriptedPolicy(partner_name, seed + 1)
    rows, waits = [], 0
    while not env.done:
        if env.actor == role:
            observation = env.observe()
            wording, order = rng.randint(0, 1), rng.randint(0, 1)
            prompt = render(observation, wording, order)
            payload = json.loads(oracle.act(env.script_observation()))
            payload["say"] = say_for(payload, rng)
            completion = json.dumps(payload)
            record = env.step(completion)
            if not record["valid_action"]:
                raise AssertionError(f"oracle action invalid at seed {seed}")
            if payload["action"]["type"] == "wait":
                waits += 1
                if waits > MAX_WAIT_ROWS:
                    continue  # still executed above; only the repeated demonstration is dropped
            rows.append({"messages": [{"role": "user", "content": prompt},
                                      {"role": "assistant", "content": completion}],
                         "meta": {"seed": seed, "variant": variant, "skin": skin, "role": role,
                                  "partner": partner_name, "difficulty": difficulty,
                                  "turn": record["actor_turn"], "action": payload["action"]["type"]}})
        else:
            env.step(partner.act(env.script_observation()))
    return rows, env.crafted[role]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--difficulty", choices=("L1", "L2"), required=True)
    parser.add_argument("--solo", type=int, default=1000)
    parser.add_argument("--coop", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    plan = [("Solo", i) for i in range(args.solo)] + [("Coop-Full", args.solo + i) for i in range(args.coop)]
    rows, completed = [], Counter()
    for variant, index in plan:
        seed = SEED_BASE + index
        episode, done = episode_rows(seed, variant, args.difficulty)
        rows.extend(episode)
        completed[(variant, done)] += 1
    by_prompt = defaultdict(set)
    for row in rows:
        by_prompt[row["messages"][0]["content"]].add(row["messages"][1]["content"])
    conflicts = {p for p, outs in by_prompt.items() if len(outs) > 1}
    seen, kept, duplicates = set(), [], 0
    for row in rows:
        key = (row["messages"][0]["content"], row["messages"][1]["content"])
        if row["messages"][0]["content"] in conflicts:
            continue
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        kept.append(row)
    val_seeds = set(random.Random(0).sample(sorted({r["meta"]["seed"] for r in kept}),
                                           int(len({r["meta"]["seed"] for r in kept}) * args.val_fraction)))
    splits = {"train": [r for r in kept if r["meta"]["seed"] not in val_seeds],
              "val": [r for r in kept if r["meta"]["seed"] in val_seeds]}
    for name, part in splits.items():
        with (args.output / f"{name}.jsonl").open("x") as handle:
            for row in part:
                handle.write(json.dumps(row) + "\n")
    report = {"difficulty": args.difficulty, "episodes": dict((f"{v}:{'done' if d else 'not_done'}", n)
                                                               for (v, d), n in completed.items()),
              "rows_generated": len(rows), "conflicting_prompts_dropped": len(conflicts),
              "rows_dropped_conflict": sum(r["messages"][0]["content"] in conflicts for r in rows),
              "duplicates_dropped": duplicates, "train_rows": len(splits["train"]), "val_rows": len(splits["val"]),
              "actions": dict(Counter(r["meta"]["action"] for r in kept)),
              "variants": dict(Counter(r["meta"]["variant"] for r in kept)),
              "partners": dict(Counter(r["meta"]["partner"] for r in kept)),
              "roles": dict(Counter(r["meta"]["role"] for r in kept)),
              "seed_range": [SEED_BASE, SEED_BASE + len(plan) - 1], "max_wait_rows_per_episode": MAX_WAIT_ROWS, "template_sha256": template_hash(),
              "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "say_templates": TEMPLATES}
    (args.output / "build_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "say_templates"}, indent=2))


if __name__ == "__main__":
    main()
