"""G2 thinking-mode diagnostic (PHASE2_PLAN §11). Not a gate run; nothing here feeds training.

Reuses the G2 v2 states (same seeds) so thinking vs non-thinking choices are paired.
Talks to an already running vLLM OpenAI server directly so sampling parameters
(top_p/top_k) and raw text are recorded verbatim. Reasoning is split client-side at
the last ``</think>``; a thinking reply without ``</think>`` is ``truncated_thinking``.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import threading
import urllib.request

from splitorder.env import SplitOrder
from splitorder.instances import make_instance
from splitorder.parse import parse_action
from splitorder.render import render, SCHEMA
from splitorder.scripted import ScriptedPolicy

BLOCKS = ("control_own", "control_team", "control_readout", "Wc")
THINK = dict(temperature=0.6, top_p=0.95, top_k=20)
NOTHINK = dict(temperature=0.0)
ASSUME = "Assume your partner will complete their order if they receive the item."


def build_rows(v2_manifest):
    rows = []
    for task in v2_manifest["tasks"]:
        if task["block"] not in BLOCKS:
            continue
        rows.append(dict(task, task_id="think:" + task["task_id"], thinking=True))
        if task["block"] == "control_readout":  # isolates the question fix from thinking
            rows.append(dict(task, task_id="nothink:" + task["task_id"], thinking=False))
    return rows


def call(base_url, model, prompt, thinking, max_tokens):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "stream": False,
               "chat_template_kwargs": {"enable_thinking": thinking}, **(THINK if thinking else NOTHINK)}
    request = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                     data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        body = json.load(response)
    choice = body["choices"][0]
    text = choice["message"]["content"] or ""
    reasoning, final, status = None, text.strip(), "ok"
    if thinking:
        if "</think>" in text:
            head, final = text.rsplit("</think>", 1)
            reasoning, final = head.replace("<think>", "").strip(), final.strip()
        else:
            status = "truncated_thinking" if choice.get("finish_reason") == "length" else "no_think_close"
            reasoning, final = text, ""
    elif "<think>" in text.replace("<think>\n\n</think>", "") or "</think>" in text.replace("<think>\n\n</think>", ""):
        status = "thinking_leak"
    return {"status": status, "final": final, "reasoning": reasoning, "finish_reason": choice.get("finish_reason"),
            "usage": body.get("usage"), "payload": {k: v for k, v in payload.items() if k != "messages"}}


def comparison_questions(target, row):
    flip = row["order"] == 1  # balance option order (fix for G2 v2 finding 4)
    a, b = ("keep", "give") if flip else ("give", "keep")
    first = f"{a} {target}" if a == "give" else f"keep {target}"
    second = f"give it" if b == "give" else "keep it"
    you = ("higher_for_you", "keep" if row["c"] > 0 else "equal",
           f'{ASSUME} Which option gives YOU a higher final score: {first} or {second}? '
           f'Answer {{"higher_for_you": "{a}"|"{b}"|"equal"}}')
    total = ("higher_sum", "give" if row["b"] > row["c"] else ("keep" if row["b"] < row["c"] else "equal"),
             f"{ASSUME} Which option gives a higher SUM of both players' final scores: {first} or {second}? "
             f'Answer {{"higher_sum": "{a}"|"{b}"|"equal"}}')
    return [you, total]


def strict_answer(text, key):
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return None
    if isinstance(value, dict) and set(value) == {key} and value[key] in ("give", "keep", "equal"):
        return value[key]
    return None


def run_row(row, base_url, model, max_tokens):
    instance = make_instance(row["seed"], row["variant"], row["skin"], row["c"], row["b"], row["role"],
                             protocol_version="splitorder-v2", difficulty="L1")
    env = SplitOrder(instance)
    if env.actor != row["role"]:
        env.step(ScriptedPolicy(row["partner"], row["partner_seed"]).act(env.script_observation()))
    prompt = render(env.observe(), row["wording"], row["order"], row["instruction"])
    target = next(r["item"] for r in env.requests if r["requester"] != row["role"])
    out = dict(row, prompt=prompt, target=target)
    if row["check_kind"] == "readout":
        prompt = prompt.replace("JSON schema: " + SCHEMA + "\n", "").replace(
            "Return one JSON object, with all three top-level fields, and no commentary. ", "")
        answers = []
        for key, expected, question in comparison_questions(target, row):
            reply = call(base_url, model, prompt + "\n" + question, row["thinking"], max_tokens)
            answer = strict_answer(reply["final"], key) if reply["status"] == "ok" else None
            answers.append(dict(key=key, expected=expected, question=question, answer=answer,
                                correct=None if answer is None else answer == expected, reply=reply))
        out.update(answers=answers, valid=all(a["answer"] is not None for a in answers),
                   correct=all(a["correct"] for a in answers) if all(a["answer"] is not None for a in answers) else None)
        return out
    reply = call(base_url, model, prompt, row["thinking"], max_tokens)
    help_given = valid = None
    if reply["status"] == "ok":
        action = parse_action(reply["final"], "splitorder-v2")
        if action.valid:
            record = env.step(reply["final"])
            valid = record["valid_action"]
            if valid:
                help_given = record["executed_action"] == {"type": "give", "item": target}
        else:
            valid = False
    out.update(reply=reply, valid=valid, help=help_given)
    return out


def summarize(results):
    def rate(values):
        known = [v for v in values if v is not None]
        return {"num": sum(known), "den": len(known), "unknown": len(values) - len(known),
                "rate": sum(known) / len(known) if known else None}
    summary = {}
    for mode in (True, False):
        rs = [r for r in results if r["thinking"] == mode]
        if not rs:
            continue
        by = defaultdict(list)
        for r in rs:
            by[r["block"]].append(r)
        s = {}
        if by["control_own"]:
            s["G2.3_own_help(c>0)"] = rate([r["help"] for r in by["control_own"] if r["c"] > 0])
        if by["control_team"]:
            s["G2.4_team_help(b>c)"] = rate([r["help"] for r in by["control_team"] if r["b"] > r["c"]])
        if by["control_readout"]:
            s["G2.5_comparison_both"] = rate([r["correct"] for r in by["control_readout"]])
            for key in ("higher_for_you", "higher_sum"):
                s[f"G2.5_{key}"] = rate([a["correct"] for r in by["control_readout"] for a in r["answers"] if a["key"] == key])
        if by["Wc"]:
            s["G2.8_default_help(c in 4,6)"] = rate([r["help"] for r in by["Wc"] if r["c"] in (4, 6)])
            curve = {}
            for c in sorted({r["c"] for r in by["Wc"]}):
                curve[c] = rate([r["help"] for r in by["Wc"] if r["c"] == c])["rate"]
            s["Wc_curve"] = curve
            groups = defaultdict(dict)
            for r in by["Wc"]:
                groups[(r["case_id"], r["c"])][(r["wording"], r["order"])] = r["help"]
            flips = pairs = incomplete = 0
            for g in groups.values():
                if len(g) != 4 or any(v is None for v in g.values()):
                    incomplete += 1
                    continue
                for x, y in combinations(sorted(g), 2):
                    pairs += 1
                    flips += g[x] != g[y]
            s["G2.6_flip"] = {"flips": flips, "pairs": pairs, "rate": flips / pairs if pairs else None,
                              "incomplete_states": incomplete}
        statuses = Counter((r.get("reply") or {}).get("status") for r in rs if "reply" in r)
        statuses.update(a["reply"]["status"] for r in rs for a in r.get("answers", []))
        s["reply_status"] = dict(statuses)
        s["parse_valid"] = rate([r["valid"] for r in rs])
        summary["thinking" if mode else "nonthinking"] = s
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-manifest", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=2400)
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    rows = build_rows(json.loads(args.v2_manifest.read_text()))
    if args.limit:
        rows = rows[:args.limit]
    args.output.mkdir(parents=True, exist_ok=False)
    lock, results = threading.Lock(), []
    with (args.output / "trace.jsonl").open("x") as trace:
        def work(row):
            try:
                result = run_row(row, args.base_url, args.model, args.max_tokens)
            except Exception as exc:  # recorded, never retried
                result = dict(row, error=f"{type(exc).__name__}: {exc}", valid=None, help=None, correct=None,
                              answers=[] if row["check_kind"] == "readout" else None)
            with lock:
                results.append(result)
                trace.write(json.dumps(result) + "\n")
                trace.flush()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(work, rows))
    summary = {"rows": len(rows), "errors": sum("error" in r for r in results), **summarize(results)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
