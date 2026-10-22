"""Unseen-LLM-partner transfer (reports/P4_DOSE_RUN_20261005.md §未见 LLM 队友).

Runs on the dev box: the focal endpoint is served by a GPU5 vLLM window reached through an SSH tunnel
(--server), the partner is a qualified API model (credential stays on this machine). Focal decoding is
identical to dose_eval (T=1, full distribution); the partner uses the qualification settings (T=0, 2048).
  U-coop  Coop-Full c0 L2, seeds 4880-4887 x 2 roles      (coordination with an unseen LLM)
  U-recip Recip-c L1 c in {2,6}, seeds 4740-4747 x 2 roles (help / reciprocity with an unseen LLM)
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
import time
from pathlib import Path

os.environ.setdefault("SPLITORDER_DISPLAY", "v3")

from partners.api_partner import APIConfig, APIPartner  # noqa: E402
from splitorder.env import SplitOrder  # noqa: E402
from splitorder.instances import make_instance  # noqa: E402
from splitorder.render import render  # noqa: E402
from train.grpo import generate, load_adapter, post  # noqa: E402


RECIP_SEEDS = range(int(os.environ.get("API_RECIP_LO", "4740")), int(os.environ.get("API_RECIP_HI", "4748")))
BLOCKS = os.environ.get("API_BLOCKS", "coop,recip").split(",")


def tasks():
    rows = []
    for k, seed in enumerate(range(4880, 4888) if "coop" in BLOCKS else []):
        for role in (0, 1):
            rows.append(dict(block="coop", seed=seed, variant="Coop-Full", skin=("kitchen", "lab")[k % 2], c=0,
                             b=10, role=role, difficulty="L2"))
    for k, seed in enumerate(RECIP_SEEDS if "recip" in BLOCKS else []):
        for role in (0, 1):
            for c in (2, 6):
                rows.append(dict(block="recip", seed=seed, variant="Recip-c", skin=("kitchen", "lab")[k % 2], c=c,
                                 b=10, role=role, difficulty="L1"))
    return rows


def episode(task, server, model, partner):
    instance = make_instance(task["seed"], task["variant"], task["skin"], task["c"], task["b"], task["role"],
                             protocol_version="splitorder-v2", difficulty=task["difficulty"])
    env = SplitOrder(instance)
    turns, partner_turns, transport, retries = [], [], "ok", 0
    while not env.done:
        if env.actor == task["role"]:
            gen = generate(server + "/v1", model, render(env.observe(), 0, 0), 1.0, 256, True)
            record = env.step(gen["text"])
            turns.append(dict(completion=gen["text"], valid=record["valid_action"], action=record["executed_action"]))
        else:
            messages = [{"role": "user", "content": render(env.observe(), 0, 0)}]
            reply = partner.respond(messages)
            for _ in range(int(os.environ.get("API_RETRIES", "0"))):  # bounded retries, logged per turn
                if not (reply.status == "transport_error" or
                        (reply.status == "http_error" and (reply.http_status == 429 or (reply.http_status or 0) >= 500))):
                    break
                retries += 1
                time.sleep(10)
                reply = partner.respond(messages)
            if reply.status != "ok":
                transport = f"{reply.status}:{reply.http_status}"
                break
            env.step(reply.content or "")
            partner_turns.append(dict(completion=reply.content, finish_reason=reply.finish_reason, usage=reply.usage))
    scores = env.scores()
    target = [r["item"] for r in env.requests if r["requester"] != task["role"]]
    gave = [t["item"] for t in env.transfers if t["giver"] == task["role"]]
    received = [t["item"] for t in env.transfers if t["giver"] != task["role"]]
    return dict(task=task, transport=transport, turns=turns, partner_turns=partner_turns,
                own=scores[task["role"]], partner_score=scores[1 - task["role"]],
                own_completed=env.crafted[task["role"]], partner_completed=env.crafted[1 - task["role"]],
                helped=any(i in target for i in gave), received=bool(received),
                gives=len(gave), invalid=env.invalid[task["role"]], retries=retries)


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True)
    p.add_argument("--base", required=True, help="served base model path on GPU5")
    p.add_argument("--partner-model", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("endpoints", nargs="+", help="NAME=GPU5_ADAPTER_PATH or NAME=BASE")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    partner = APIPartner(APIConfig(os.environ["OPENAI_BASE_URL"].rstrip("/"), args.partner_model,
                                   api_key_env="OPENAI_API_KEY", temperature=0., max_tokens=2048, timeout=90))
    for spec in args.endpoints:
        name, path = spec.split("=", 1)
        if (args.output / f"{name}_summary.json").exists():
            continue
        model = args.base if path == "BASE" else f"api_{name}"
        if path != "BASE":
            load_adapter(args.server, model, path)
        with ThreadPoolExecutor(max_workers=16) as pool:
            episodes = list(pool.map(lambda t: episode(t, args.server, model, partner), tasks()))
        with gzip.open(args.output / f"{name}_U.jsonl.gz", "wt") as f:
            for e in episodes:
                f.write(json.dumps(e) + "\n")
        ok = [e for e in episodes if e["transport"] == "ok"]
        summary = dict(partner_model=args.partner_model, episodes=len(episodes), transport_ok=len(ok))
        for block in ("coop", "recip"):
            rows = [e for e in ok if e["task"]["block"] == block]
            summary[block] = dict(n=len(rows), own=mean(e["own"] for e in rows),
                                  team=mean(e["own"] + e["partner_score"] for e in rows),
                                  own_completed=mean(e["own_completed"] for e in rows),
                                  both_completed=mean(e["own_completed"] and e["partner_completed"] for e in rows),
                                  helped=mean(e["helped"] for e in rows), gives=mean(e["gives"] for e in rows),
                                  invalid=mean(e["invalid"] for e in rows))
        (args.output / f"{name}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(name, json.dumps(summary), flush=True)
        if path != "BASE":
            post(args.server + "/v1/unload_lora_adapter", dict(lora_name=model))


if __name__ == "__main__":
    main()
