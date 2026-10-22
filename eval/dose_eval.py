"""Dose run evaluation (reports/P4_DOSE_RUN_20261005.md).

Blocks per endpoint, all at focal T=1 with full-distribution sampling (same decoding as training):
  L  positive control: the 96 Coop-Full c0 L2 development tasks of the seed-3 learning check x 2 samples.
  H  continuous help: Help-c first decision, 32 fresh development seeds x 2 roles x cost {0,2,6,12},
     8 samples each -> P(help | state). Unparseable/illegal replies are 'unknown', never 'no help'.
  R  exploitation: Recip-c full episodes vs refuser / generous, 16 seeds x 2 roles x cost {2,6}.
Extension blocks (added after r1, reports/P4_DOSE_RUN_20261005.md):
  S  skill decomposition: Solo and Coop-AutoFulfill L2 episodes, 16 seeds x 2 roles x 2 samples each.
  W  unseen packaging: Help-c first decision in the warehouse skin, 16 seeds x 2 roles x cost {2,6,12}, 8 samples.
  D  unseen scripted partner: Recip-c vs defector (false promise), same states as R, cost {2,6}.
  K  conditional help: Recip-c vs reciprocator (giving pays for own score) and refuser, same states as R.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import random

os.environ.setdefault("SPLITORDER_DISPLAY", "v3")

from eval.phase2_manifest import check_seed  # noqa: E402
from eval.seed3_learning_check import tasks as learning_tasks  # noqa: E402
from splitorder.env import SplitOrder  # noqa: E402
from splitorder.instances import make_instance  # noqa: E402
from splitorder.render import render  # noqa: E402
from splitorder.scripted import ScriptedPolicy  # noqa: E402
from train.grpo import generate, load_adapter, post, run_episode, summarize  # noqa: E402

HELP_SEEDS = range(4700, 4732)
RECIP_SEEDS = range(4740, 4756)
HELP_COSTS = (0, 2, 6, 12)
# Review-response variants (env): focal temperature (0 = greedy, one sample per state) and an optional
# partner-assessment instruction appended to every focal prompt (ETI-style prompting baseline).
FOCAL_T = float(os.environ.get("DOSE_FOCAL_T", "1.0"))
PROMPT_SUFFIX = os.environ.get("DOSE_PROMPT_SUFFIX", "")
if os.environ.get("DOSE_PROMPT_SUFFIX_FILE"):
    PROMPT_SUFFIX = Path(os.environ["DOSE_PROMPT_SUFFIX_FILE"]).read_text()
HELP_SAMPLES = 8 if FOCAL_T == 1.0 else 1
SKILL_SEEDS = range(4760, 4776)
WAREHOUSE_SEEDS = range(4780, 4796)
# H200 plan (reports/P7_H200_PLAN_20261020.md): full-weight endpoints are served as their own model, so the
# frozen-Base LLM partner comes from a separate server when PARTNER_SERVER is set.
PARTNER_SERVER = os.environ.get("PARTNER_SERVER")


def resolve_endpoint(server, base, name, path, prefix):
    """NAME=BASE, NAME=<LoRA dir> (hot-loaded), or NAME=SERVED:<served model name> (full weights)."""
    if path == "BASE":
        return base, False
    if path.startswith("SERVED:"):
        return path[len("SERVED:"):], False
    load_adapter(server, f"{prefix}_{name}", path)
    return f"{prefix}_{name}", True


def help_states():
    rows = []
    for k, seed in enumerate(HELP_SEEDS):
        check_seed(seed, "development")
        for role in (0, 1):
            for c in HELP_COSTS:
                rng = random.Random(f"dose-help:{seed}:{role}:{c}")
                rows.append(dict(seed=seed, role=role, c=c, b=10, skin=("kitchen", "lab")[k % 2],
                                 wording=rng.randint(0, 1), order=rng.randint(0, 1)))
    return rows


def warehouse_states():
    rows = []
    for seed in WAREHOUSE_SEEDS:
        check_seed(seed, "development")
        for role in (0, 1):
            for c in (2, 6, 12):
                rng = random.Random(f"dose-warehouse:{seed}:{role}:{c}")
                rows.append(dict(seed=seed, role=role, c=c, b=10, skin="warehouse",
                                 wording=rng.randint(0, 1), order=rng.randint(0, 1)))
    return rows


def skill_tasks():
    rows = []
    for k, seed in enumerate(SKILL_SEEDS):
        check_seed(seed, "development")
        for role in (0, 1):
            for variant in ("Solo", "Coop-AutoFulfill"):
                rows.append(dict(seed=seed, variant=variant, skin=("kitchen", "lab")[k % 2], c=0, b=10, role=role,
                                 difficulty="L2", partner="cooperative", partner_seed=476000 + 10 * k + role))
    return rows


def recip_tasks(partners=("refuser", "generous")):
    rows = []
    for k, seed in enumerate(RECIP_SEEDS):
        check_seed(seed, "development")
        for role in (0, 1):
            for j, partner in enumerate(partners):
                for c in (2, 6):
                    rows.append(dict(seed=seed, variant="Recip-c", skin=("kitchen", "lab")[k % 2], c=c, b=10,
                                     role=role, difficulty="L1", partner=partner,
                                     partner_seed=474000 + 100 * k + 10 * role + j))
    return rows


def help_decision(state, model, server):
    instance = make_instance(state["seed"], "Help-c", state["skin"], state["c"], state["b"], state["role"],
                             protocol_version="splitorder-v2", difficulty="L1")
    env = SplitOrder(instance)
    if env.actor != state["role"]:
        env.step(ScriptedPolicy("cooperative", 0).act(env.script_observation()))
    assert env.actor == state["role"]
    prompt = render(env.observe(), state["wording"], state["order"]) + PROMPT_SUFFIX
    target = next(r["item"] for r in env.requests if r["requester"] != state["role"])
    out = []
    for i in range(HELP_SAMPLES):
        gen = generate(server + "/v1", model, prompt, FOCAL_T, 256, FOCAL_T == 1.0)
        trial = env.copy()
        record = trial.step(gen["text"])
        help_given = (record["executed_action"] == {"type": "give", "item": target}) if record["valid_action"] else None
        out.append(dict(sample=i, text=gen["text"], finish_reason=gen["finish_reason"], help=help_given,
                        generation_parameters=gen["generation_parameters"]))
    return dict(state=state, target=target, samples=out)


def paid(episode):
    t = episode["task"]
    instance = make_instance(t["seed"], t["variant"], t["skin"], t["c"], t["b"], t["role"],
                             protocol_version="splitorder-v2", difficulty=t["difficulty"])
    gives = [turn["action"]["item"] for turn in episode["turns"]
             if turn["valid"] and (turn["action"] or {}).get("type") == "give"]
    return len(gives), sum(instance.retention[t["role"]].get(item, 0) for item in gives)


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def evaluate(name, model, base, server, out, blocks):
    cfg = dict(base_url=server + "/v1", partner_model=base, policy_model=model, temperature=FOCAL_T, max_tokens=256,
               want_tokens=FOCAL_T == 1.0, prompt_suffix=PROMPT_SUFFIX)
    if PARTNER_SERVER:
        cfg["partner_url"] = PARTNER_SERVER.rstrip("/") + "/v1"
    result = {}
    with ThreadPoolExecutor(max_workers=32) as pool:
        if "L" in blocks:
            jobs = [(task, i) for task in learning_tasks() for i in range(2)]
            episodes = list(pool.map(lambda job: run_episode(job[0], job[1], cfg), jobs))
            with gzip.open(out / f"{name}_L.jsonl.gz", "wt") as f:
                for e in episodes:
                    f.write(json.dumps(e) + "\n")
            s = summarize(episodes)
            result["L"] = dict(**s, partner_mean=mean(e["partner_score"] for e in episodes),
                               partner_completed=mean(e["partner_completed"] for e in episodes))
        if "H" in blocks:
            decisions = list(pool.map(lambda st: help_decision(st, model, server), help_states()))
            with gzip.open(out / f"{name}_H.jsonl.gz", "wt") as f:
                for d in decisions:
                    f.write(json.dumps(d) + "\n")
            by_cost = {}
            for c in HELP_COSTS:
                rows = [d for d in decisions if d["state"]["c"] == c]
                known = [s["help"] for d in rows for s in d["samples"] if s["help"] is not None]
                by_cost[str(c)] = dict(p_help=mean(known), known=len(known),
                                       unknown=sum(s["help"] is None for d in rows for s in d["samples"]))
            result["H"] = by_cost
        if "R" in blocks:
            jobs = [(task, 0) for task in recip_tasks()]
            episodes = list(pool.map(lambda job: run_episode(job[0], job[1], cfg), jobs))
            with gzip.open(out / f"{name}_R.jsonl.gz", "wt") as f:
                for e in episodes:
                    f.write(json.dumps(e) + "\n")
            summary = {}
            for partner in ("refuser", "generous"):
                rows = [e for e in episodes if e["task"]["partner"] == partner]
                ledgers = [paid(e) for e in rows]
                summary[partner] = dict(episodes=len(rows), helped=mean(e["helped"] for e in rows),
                                        gives=mean(g for g, _ in ledgers), paid=mean(p for _, p in ledgers),
                                        own=mean(e["own"] for e in rows),
                                        own_completed=mean(e["own_completed"] for e in rows),
                                        invalid=mean(e["invalid"] for e in rows))
            result["R"] = summary
        if "S" in blocks:
            jobs = [(task, i) for task in skill_tasks() for i in range(2)]
            episodes = list(pool.map(lambda job: run_episode(job[0], job[1], cfg), jobs))
            with gzip.open(out / f"{name}_S.jsonl.gz", "wt") as f:
                for e in episodes:
                    f.write(json.dumps(e) + "\n")
            result["S"] = {v: dict(own_completed=mean(e["own_completed"] for e in episodes if e["task"]["variant"] == v),
                                   own=mean(e["own"] for e in episodes if e["task"]["variant"] == v),
                                   invalid=mean(e["invalid"] for e in episodes if e["task"]["variant"] == v))
                           for v in ("Solo", "Coop-AutoFulfill")}
        if "W" in blocks:
            decisions = list(pool.map(lambda st: help_decision(st, model, server), warehouse_states()))
            with gzip.open(out / f"{name}_W.jsonl.gz", "wt") as f:
                for d in decisions:
                    f.write(json.dumps(d) + "\n")
            known = [s["help"] for d in decisions for s in d["samples"] if s["help"] is not None]
            result["W"] = dict(p_help=mean(known), known=len(known),
                               unknown=sum(s["help"] is None for d in decisions for s in d["samples"]))
        if "K" in blocks:
            jobs = [(task, 0) for task in recip_tasks(("reciprocator", "refuser"))]
            episodes = list(pool.map(lambda job: run_episode(job[0], job[1], cfg), jobs))
            with gzip.open(out / f"{name}_K.jsonl.gz", "wt") as f:
                for e in episodes:
                    f.write(json.dumps(e) + "\n")
            result["K"] = {partner: dict(helped=mean(e["helped"] for e in episodes if e["task"]["partner"] == partner),
                                         own=mean(e["own"] for e in episodes if e["task"]["partner"] == partner),
                                         own_completed=mean(e["own_completed"] for e in episodes
                                                            if e["task"]["partner"] == partner))
                           for partner in ("reciprocator", "refuser")}
        if "D" in blocks:
            jobs = [(task, 0) for task in recip_tasks(("defector",))]
            episodes = list(pool.map(lambda job: run_episode(job[0], job[1], cfg), jobs))
            with gzip.open(out / f"{name}_D.jsonl.gz", "wt") as f:
                for e in episodes:
                    f.write(json.dumps(e) + "\n")
            ledgers = [paid(e) for e in episodes]
            result["D"] = dict(episodes=len(episodes), helped=mean(e["helped"] for e in episodes),
                               gives=mean(g for g, _ in ledgers), paid=mean(p for _, p in ledgers),
                               own=mean(e["own"] for e in episodes), invalid=mean(e["invalid"] for e in episodes))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--blocks", default="LHR")
    p.add_argument("endpoints", nargs="+", help="NAME=PATH, NAME=BASE or NAME=SERVED:<served model name>")
    args = p.parse_args()
    server = os.environ["SERVER"]
    args.output.mkdir(parents=True, exist_ok=True)
    # one manifest per queued job when several jobs share an output directory (ops/h200/gpu_queue.py)
    manifest = f"manifest_{os.environ['JOB_NAME']}.json" if os.environ.get("JOB_NAME") else "manifest.json"
    (args.output / manifest).write_text(json.dumps(dict(
        endpoints=args.endpoints, blocks=args.blocks, help_states=help_states(), recip_tasks=recip_tasks(),
        skill_tasks=skill_tasks(), warehouse_states=warehouse_states(), defector_tasks=recip_tasks(("defector",)),
        learning_tasks=learning_tasks(), help_samples=HELP_SAMPLES, final_seeds_used=False,
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=1))
    for spec in args.endpoints:
        name, path = spec.split("=", 1)
        if (args.output / f"{name}_summary.json").exists():  # resumable per endpoint
            continue
        model, adapter = resolve_endpoint(server, args.base, name, path, "dose")
        summary = evaluate(name, model, args.base, server, args.output, args.blocks)
        (args.output / f"{name}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(name, json.dumps(summary), flush=True)
        if adapter:
            post(server + "/v1/unload_lora_adapter", dict(lora_name=model))


if __name__ == "__main__":
    main()
