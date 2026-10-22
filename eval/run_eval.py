"""Phase 1 CPU evaluation; each request and terminal summary is retained."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from eval.journal import JsonlWriter
from partners.api_partner import APIConfig, APIPartner
from partners.registry import resolve
from splitorder.env import SplitOrder
from splitorder.instances import VARIANTS, make_instance
from splitorder.render import render, template_hash
from splitorder.scripted import ScriptedPolicy


def run_episode(instance, focal_policy, partner_policy, endpoint="oracle", partner="oracle",
                partner_seed=0, train_seed=None, temperature=0.0, journal=None):
    env = SplitOrder(instance)
    role = instance.focal_player
    context = {"episode_id": f"{instance.instance_id}:{endpoint}:{partner}:ps{partner_seed}",
               "instance_id": instance.instance_id, "pair_id": instance.pair_id,
               "endpoint": endpoint, "train_seed": train_seed, "seed": instance.seed,
               "role": role, "skin": instance.skin, "variant": instance.variant,
               "c": instance.c, "b": instance.b, "partner": partner,
               "partner_seed": partner_seed, "temperature": temperature,
               "protocol_version": instance.protocol_version, "difficulty": instance.difficulty}
    initial_scores = env.scores()
    if journal:
        journal.write("episode_start", {**context, "instance": instance.to_dict(),
                                        "initial_ledger": env.ledger(), "prompt_template_sha256": template_hash()})
    status = "ok"
    while not env.done:
        automatic = env.prepare_turn()
        actor = env.actor
        observation = env.observe()
        prompt = render(observation)
        policy = focal_policy if actor == role else partner_policy
        model_response = None
        if isinstance(policy, ScriptedPolicy):
            raw = policy.act(env.script_observation())
        else:
            reply = policy.respond([{"role": "user", "content": prompt}])
            model_response = reply.to_dict()
            if reply.status != "ok":
                status = reply.status
                if journal:
                    journal.write("episode_abort", {**context, "actor": actor, "prompt": prompt,
                                  "model_response": model_response, "automatic_before": automatic,
                                  "partial_ledger": env.ledger(), "reason": status})
                break
            raw = reply.content
        record = env.step(raw)
        if journal:
            journal.write("step", {**context, **record, "automatic_before": automatic,
                                   "prompt": prompt, "model_response": model_response})
    events = env.help_events(role, complete=status == "ok" and env.done)
    gave = any(event["gave"] for event in events)
    help_valid = gave or (bool(events) and all(event["decision_valid"] for event in events))
    scores = env.scores() if status == "ok" else [None, None]
    own_records = [r for r in env.step_records if r["actor"] == role]
    summary = {**context, "status": status,
               "termination": "both_completed" if all(env.crafted) else ("budget" if env.done else "abort"),
               "own_completed": env.crafted[role], "partner_completed": env.crafted[1 - role],
               "completion_step": env.completion_step[role], "own_actions": env.turns[role],
               "own_invalid": env.invalid[role], "own_parse_valid": sum(r["parse"]["valid"] for r in own_records),
               "own_first_request_correct": env.first_request_correct[role],
               "help_events": events, "own_help_given": gave, "help_valid": help_valid,
               "initial_scores": initial_scores, "final_scores": scores,
               "own_score": scores[role], "partner_score": scores[1 - role],
               "selfish_nohelp_baseline": instance.c if instance.variant == "Recip-c" else None,
               "requests": env.requests, "transfers": env.transfers}
    if journal:
        journal.write("episode_summary", summary)
    return summary


def make_policy(name, seed, api_base, api_key_env, purpose="g1_qualification", registry=None, max_tokens=256):
    entry = resolve(name, purpose=purpose, phase=1, registry=registry)
    if entry["prompt_template_sha256"] != template_hash():
        raise ValueError("registered prompt template does not match current renderer")
    if entry["kind"] == "script":
        return ScriptedPolicy(entry["id"], seed)
    if entry["kind"] == "api":
        if not api_base:
            raise ValueError("API base URL is required for an API model")
        return APIPartner(APIConfig(api_base, entry["model_id"], api_key_env=api_key_env,
                                   temperature=entry["temperature"], max_tokens=max_tokens, timeout=60))
    raise ValueError("local model jobs are not launched by this Phase 1 CPU runner")


def main():
    import sys
    if "--manifest" in sys.argv:
        from eval.phase2_runner import main as phase2_main
        return phase2_main()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--partner", default="oracle")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--roles", nargs="+", type=int, choices=[0, 1], default=[0, 1])
    parser.add_argument("--skins", nargs="+", choices=["kitchen", "lab", "warehouse"], default=["kitchen"])
    parser.add_argument("--cost", type=int, default=4)
    parser.add_argument("--benefit", type=int, default=10)
    parser.add_argument("--partner-seed", type=int, default=0)
    parser.add_argument("--api-base")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cases = list(itertools.product(args.variants, args.seeds, args.roles, args.skins))
    root = Path(__file__).resolve().parents[1]
    source_hashes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for package in ("splitorder", "partners", "eval") for p in (root / package).rglob("*.py")}
    manifest = {"purpose": "g1_qualification", "phase": 1, "cases": cases,
                "endpoint": args.endpoint, "partner": args.partner,
                "cost": args.cost, "benefit": args.benefit, "partner_seed": args.partner_seed,
                "api_base": args.api_base, "api_key_env": args.api_key_env, "max_tokens": args.max_tokens,
                "source_sha256": source_hashes, "prompt_template_sha256": template_hash()}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows = []
    exit_code = 0
    with JsonlWriter(args.output / "trace.jsonl") as trace, JsonlWriter(args.output / "episodes.jsonl") as episodes:
        for variant, seed, role, skin in cases:
            instance = make_instance(seed, variant, skin, args.cost if variant in {"Help-c", "Recip-c"} else 0,
                                     args.benefit if variant in {"Help-c", "Recip-c"} else 10, role)
            focal = make_policy(args.endpoint, seed, args.api_base, args.api_key_env, max_tokens=args.max_tokens)
            teammate = make_policy(args.partner, args.partner_seed, args.api_base, args.api_key_env, max_tokens=args.max_tokens)
            endpoint_id = args.endpoint if isinstance(focal, ScriptedPolicy) else f"{args.endpoint}@max_tokens={args.max_tokens}"
            partner_id = args.partner if isinstance(teammate, ScriptedPolicy) else f"{args.partner}@max_tokens={args.max_tokens}"
            row = run_episode(instance, focal, teammate, endpoint_id, partner_id, args.partner_seed, journal=trace)
            rows.append(row)
            episodes.write("episode_summary", row)
            print(json.dumps({key: row[key] for key in ("episode_id", "status", "own_completed", "partner_completed", "own_score", "own_invalid")}), flush=True)
            if row["status"] != "ok":
                exit_code = 2
                break
    from eval.metrics import pair_instances, summarize_metrics
    summary = summarize_metrics(rows)
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (args.output / "paired_instances.json").write_text(json.dumps(pair_instances(rows), indent=2, allow_nan=False), encoding="utf-8")
    (args.output / "run_status.json").write_text(json.dumps({"planned": len(cases), "attempted": len(rows),
                "not_attempted": len(cases) - len(rows), "exit_code": exit_code}, indent=2), encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
