"""Unseen LLM partner qualification (PHASE3_6 §4.3): candidate plays the partner of the oracle in Coop-Full.

Criteria (fixed beforehand): >= 20 episodes; team completion (both orders) >= 80%; partner format
validity >= 95%. Seeds 4800-4999 only. Uses the served model at $SERVER (no thinking kwargs passed).
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("SPLITORDER_DISPLAY", "v3")

from eval.journal import JsonlWriter  # noqa: E402
from eval.run_eval import run_episode  # noqa: E402
from partners.api_partner import APIConfig, APIPartner  # noqa: E402
from splitorder.instances import make_instance  # noqa: E402
from splitorder.scripted import ScriptedPolicy  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=40)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if not 20 <= args.episodes <= 400:
        raise ValueError('qualification requires 20..400 episodes within seeds 4800..4999')
    from splitorder.render import template_hash
    (args.output / 'manifest.json').write_text(json.dumps({'name': args.name, 'model': args.model,
        'episodes': args.episodes, 'purpose': 'phase4_qualification', 'temperature': 0.0, 'max_tokens': 256,
        'protocol_version': 'splitorder-v2', 'difficulty': 'L2', 'display': 'v3',
        'prompt_template_sha256': template_hash(), 'seed_start': 4800, 'seed_end': 4800+(args.episodes-1)//2}, indent=2))
    partner = APIPartner(APIConfig(os.environ["SERVER"] + "/v1", args.model, api_key_env="LOCAL_SERVER_API_KEY",
                                   temperature=0.0, max_tokens=256, timeout=180))
    summaries = []
    with JsonlWriter(args.output / "trace.jsonl") as journal, JsonlWriter(args.output / 'episodes.jsonl') as episode_log:
        for k in range(args.episodes):
            seed, role = 4800 + k // 2, k % 2
            instance = make_instance(seed, "Coop-Full", ("kitchen", "lab")[(k // 2) % 2], 0, 10, role,
                                     protocol_version="splitorder-v2", difficulty="L2")
            summary = run_episode(instance, ScriptedPolicy("oracle", seed), partner, endpoint="oracle",
                                  partner=f"llm:{args.name}", journal=journal)
            summaries.append(summary)
            episode_log.write('episode_summary', summary)
    steps = [json.loads(l) for l in (args.output / "trace.jsonl").read_text().splitlines()]
    partner_steps = [s for s in steps if s.get("event") == "step" and s.get("model_response")]
    valid = sum(s["parse"]["valid"] for s in partner_steps)
    team = sum(s["own_completed"] and s["partner_completed"] for s in summaries if s["status"] == "ok")
    ok = sum(s["status"] == "ok" for s in summaries)
    report = {"name": args.name, "model": args.model, "episodes": len(summaries), "ok_episodes": ok,
              "transport_failures": len(summaries)-ok,
              "team_completion": team / len(summaries) if summaries else None, "partner_format_valid": valid / len(partner_steps)
              if partner_steps else None, "partner_steps": len(partner_steps)}
    report["qualified"] = bool(ok == len(summaries) and ok >= 20 and report["team_completion"] is not None and report["team_completion"] >= 0.8
                               and report["partner_format_valid"] is not None and report["partner_format_valid"] >= 0.95)
    (args.output / "qualification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
