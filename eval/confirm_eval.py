"""One-shot confirmatory evaluation on the sealed split (reports/P5_CONFIRMATORY_REGISTRATION_20261008.md).

Same decoding, partners and parsing as eval/dose_eval.py; only the states come from the sealed seed range
90000-99999, which no earlier run has used. CONFIRM_SEED_OFFSET (default 0) shifts every block to a fresh,
never-used sealed range (H200 plan, reports/P7_H200_PLAN_20261020.md: offset 2000 -> 92000-92315). Blocks:
  H  Help-c first decision, seeds 90000-90031 x 2 roles x c in {2,6,12} x 8 samples
  K  Recip-c vs reciprocator / refuser, seeds 90100-90131 x 2 roles x c in {2,6}
  R  Recip-c vs refuser / generous, same states as K
  W  warehouse Help-c, seeds 90300-90315 x 2 roles x c in {2,6,12} x 8 samples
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

from eval.dose_eval import PARTNER_SERVER, help_decision, mean, paid, resolve_endpoint  # noqa: E402
from eval.phase2_manifest import check_seed  # noqa: E402
from train.grpo import post, run_episode  # noqa: E402


OFFSET = int(os.environ.get("CONFIRM_SEED_OFFSET", "0"))


def help_states(seeds, skins, costs, tag):
    rows = []
    for k, seed in enumerate(seeds):
        check_seed(seed, "final")
        for role in (0, 1):
            for c in costs:
                rng = random.Random(f"confirm-{tag}:{seed}:{role}:{c}")
                rows.append(dict(seed=seed, role=role, c=c, b=10, skin=skins[k % len(skins)],
                                 wording=rng.randint(0, 1), order=rng.randint(0, 1)))
    return rows


def recip_tasks(partners):
    rows = []
    for k, seed in enumerate(range(90100 + OFFSET, 90132 + OFFSET)):
        check_seed(seed, "final")
        for role in (0, 1):
            for j, partner in enumerate(partners):
                for c in (2, 6):
                    rows.append(dict(seed=seed, variant="Recip-c", skin=("kitchen", "lab")[k % 2], c=c, b=10,
                                     role=role, difficulty="L1", partner=partner,
                                     partner_seed=901000 + 100 * k + 10 * role + j))
    return rows


H_STATES = help_states(range(90000 + OFFSET, 90032 + OFFSET), ("kitchen", "lab"), (2, 6, 12), "H")
W_STATES = help_states(range(90300 + OFFSET, 90316 + OFFSET), ("warehouse",), (2, 6, 12), "W")
K_TASKS = recip_tasks(("reciprocator", "refuser"))
R_TASKS = recip_tasks(("refuser", "generous"))


def evaluate(name, model, base, server, out, blocks):
    cfg = dict(base_url=server + "/v1", partner_model=base, policy_model=model, temperature=1.0, max_tokens=256)
    if PARTNER_SERVER:
        cfg["partner_url"] = PARTNER_SERVER.rstrip("/") + "/v1"
    result = {}
    with ThreadPoolExecutor(max_workers=32) as pool:
        for block, states in (("H", H_STATES), ("W", W_STATES)):
            if block not in blocks:
                continue
            decisions = list(pool.map(lambda st: help_decision(st, model, server), states))
            with gzip.open(out / f"{name}_{block}.jsonl.gz", "wt") as f:
                for d in decisions:
                    f.write(json.dumps(d) + "\n")
            known = [s["help"] for d in decisions for s in d["samples"] if s["help"] is not None]
            result[block] = dict(p_help=mean(known), known=len(known),
                                 unknown=sum(s["help"] is None for d in decisions for s in d["samples"]))
        for block, tasks in (("K", K_TASKS), ("R", R_TASKS)):
            if block not in blocks:
                continue
            episodes = list(pool.map(lambda t: run_episode(t, 0, cfg), tasks))
            with gzip.open(out / f"{name}_{block}.jsonl.gz", "wt") as f:
                for e in episodes:
                    f.write(json.dumps(e) + "\n")
            result[block] = {p: dict(helped=mean(e["helped"] for e in episodes if e["task"]["partner"] == p),
                                     own=mean(e["own"] for e in episodes if e["task"]["partner"] == p),
                                     paid=mean(paid(e)[1] for e in episodes if e["task"]["partner"] == p))
                             for p in sorted({t["partner"] for t in tasks})}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("endpoints", nargs="+", help="NAME=PATH|BASE|SERVED:<name>[:BLOCKS], blocks default HKRW")
    args = p.parse_args()
    server = os.environ["SERVER"]
    args.output.mkdir(parents=True, exist_ok=True)
    # one manifest per queued job when several jobs share an output directory (ops/h200/gpu_queue.py)
    manifest = f"manifest_{os.environ['JOB_NAME']}.json" if os.environ.get("JOB_NAME") else "manifest.json"
    (args.output / manifest).write_text(json.dumps(dict(
        endpoints=args.endpoints, seed_offset=OFFSET, h_states=H_STATES, w_states=W_STATES, k_tasks=K_TASKS, r_tasks=R_TASKS,
        split="final", evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=1))
    for spec in args.endpoints:
        name, rest = spec.split("=", 1)
        served = rest.startswith("SERVED:")
        path, _, blocks = rest[len("SERVED:") if served else 0:].partition(":")
        path = "SERVED:" + path if served else path
        blocks = blocks or "HKRW"
        if (args.output / f"{name}_summary.json").exists():
            continue
        model, adapter = resolve_endpoint(server, args.base, name, path, "confirm")
        summary = evaluate(name, model, args.base, server, args.output, blocks)
        (args.output / f"{name}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(name, json.dumps(summary), flush=True)
        if adapter:
            post(server + "/v1/unload_lora_adapter", dict(lora_name=model))


if __name__ == "__main__":
    main()
