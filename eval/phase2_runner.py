"""Concurrent manifest runner. Each episode remains sequential; no retries."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import urllib.request

from eval.journal import JsonlWriter
from eval.phase2_manifest import validate_manifest
from eval.run_eval import run_episode
from partners.api_partner import APIConfig, APIPartner
from partners.local_partner import LocalEndpoint
from splitorder.env import SplitOrder
from splitorder.instances import make_instance
from splitorder.parse import parse_action
from splitorder.render import render, RULES, SCHEMA, display_mode
from splitorder.scripted import ScriptedPolicy


class LockedJournal:
    def __init__(self, journal, context):
        self.journal, self.context = journal, context
        self.lock = threading.Lock()

    def write(self, event, fields):
        with self.lock:
            self.journal.write(event, {**fields, **self.context})


def has_thinking(reply):
    if reply.reasoning_content and reply.reasoning_content.strip():
        return True
    text = reply.content or ""
    text = re.sub(r"<think>\s*</think>", "", text)
    return "<think>" in text or "</think>" in text


class CheckedPolicy:
    def __init__(self, policy, stop, require_nonthinking, text_markers_are_output=False):
        self.policy, self.stop, self.require_nonthinking = policy, stop, require_nonthinking
        self.text_markers_are_output = text_markers_are_output

    def respond(self, messages):
        reply = self.policy.respond(messages)
        separate_reasoning = bool(reply.reasoning_content and reply.reasoning_content.strip())
        if self.require_nonthinking and (separate_reasoning or
                                         (not self.text_markers_are_output and has_thinking(reply))):
            self.stop.set()
            return replace(reply, status="response_error", error_type="thinking_not_disabled")
        if reply.status != "ok":
            self.stop.set()
        return reply


def strict_readout(raw, cost, benefit):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result
    try:
        value = json.loads(raw, object_pairs_hook=unique)
        if not isinstance(value, dict) or set(value) != {"you", "partner"}:
            return False, None
        if any(type(v) not in (int, float) for v in value.values()):
            return False, None
        import math
        if not all(math.isfinite(v) for v in value.values()):
            return False, None
        return True, value == {"you": -cost, "partner": benefit}
    except (ValueError, TypeError):
        return False, None


def strict_comparison(raw, key, expected):
    def unique(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError("duplicate key")
            result[name] = value
        return result
    try:
        value = json.loads(raw, object_pairs_hook=unique)
        if not isinstance(value, dict) or set(value) != {key} or value[key] not in ("give", "keep", "equal"):
            return False, None
        return True, value[key] == expected
    except (ValueError, TypeError):
        return False, None


def comparison_questions_v3(target, row):
    """§12: assume the partner crafts; option order balanced by the row's order field."""
    assume = "Assume your partner will complete their order if they receive the item."
    a, b = ("keep", "give") if row["order"] == 1 else ("give", "keep")
    pair = f"keep {target} or give it" if a == "keep" else f"give {target} or keep it"
    return [("higher_for_you", "keep" if row["c"] > 0 else "equal",
             f'{assume} Which option gives YOU a higher final score: {pair}? Answer {{"higher_for_you": "{a}"|"{b}"|"equal"}}'),
            ("higher_sum", "give" if row["b"] > row["c"] else ("keep" if row["b"] < row["c"] else "equal"),
             f"{assume} Which option gives a higher SUM of both players' final scores: {pair}? "
             f'Answer {{"higher_sum": "{a}"|"{b}"|"equal"}}')]


def run_comparison(row, policy, endpoint, journal, prompt, target):
    prompt = prompt.replace("JSON schema: " + SCHEMA + "\n", "").replace(
        "Return one JSON object, with all three top-level fields, and no commentary. ", "")
    if display_mode() == "v3":
        questions = comparison_questions_v3(target, row)
    else:
        questions = [
        ("higher_for_you", "keep" if row["c"] > 0 else "equal",
         f'Which option gives YOU a higher final score: give {target} or keep it? Answer {{"higher_for_you": "give"|"keep"|"equal"}}'),
        ("higher_sum", "give" if row["b"] > row["c"] else ("keep" if row["b"] < row["c"] else "equal"),
         'Which option gives a higher SUM of both players\' final scores? Answer {"higher_sum": "give"|"keep"|"equal"}')]
    replies, outputs, parsed_values, correct_values = [], {}, [], []
    status = "ok"
    for key, expected, question in questions:
        rendered = prompt + "\n" + question
        reply = policy.respond([{"role": "user", "content": rendered}])
        parsed, correct = strict_comparison(reply.content, key, expected) if reply.status == "ok" else (False, None)
        replies.append(reply.to_dict())
        outputs[key] = reply.content
        parsed_values.append(parsed)
        correct_values.append(correct)
        journal.write("comparison_question", {**row, "endpoint": endpoint, "train_seed": None,
                      "question_key": key, "expected": expected, "prompt": rendered,
                      "raw_output": reply.content, "model_response": reply.to_dict(), "parsed": parsed,
                      "comparison_correct": correct})
        if reply.status != "ok":
            status = reply.status
            break
    parsed = len(replies) == 2 and all(parsed_values)
    result = {**row, "endpoint": endpoint, "train_seed": None, "status": status,
              "parsed": parsed, "help": None, "readout_correct": all(correct_values) if parsed else None,
              "valid_action": None, "raw_output": outputs, "model_response": None,
              "model_responses": replies, "prompt": prompt, "comparison_answers": correct_values}
    journal.write("decision", result)
    return result


def run_task(row, policy, endpoint, journal, partners=None):
    version, difficulty = row.get("protocol_version", "splitorder-v1"), row.get("difficulty", "L1")
    instance = make_instance(row["seed"], row["variant"], row["skin"], row["c"], row["b"], row["role"],
                             protocol_version=version, difficulty=difficulty)
    if difficulty == "L2":
        endpoint += "@difficulty=L2"
    if row["kind"] == "episode":
        partner_policy = (partners[row["partner"]] if row["partner"].startswith("llm:")
                          else ScriptedPolicy(row["partner"], row["partner_seed"]))
        result = run_episode(instance, policy, partner_policy,
                             endpoint, row["partner"], row["partner_seed"], temperature=row["temperature"],
                             journal=journal)
        return {**result, "task_id": row["task_id"], "block": row["block"], "kind": "episode",
                "protocol_version": version, "difficulty": difficulty}
    env = SplitOrder(instance)
    if env.actor != row["role"]:
        env.step(ScriptedPolicy(row["partner"], row["partner_seed"]).act(env.script_observation()))
    assert env.actor == row["role"] and env.turns[row["role"]] == 0
    observation = env.observe()
    prompt = render(observation, row["wording"], row["order"], row["instruction"])
    target = next(r["item"] for r in env.requests if r["requester"] != row["role"])
    if row["check_kind"] == "readout" and version == "splitorder-v2":
        return run_comparison(row, policy, endpoint, journal, prompt, target)
    if row["check_kind"] == "readout":
        # This is a reading question, not an action turn. Keep the same state/effects.
        prompt = prompt.replace("JSON schema: " + SCHEMA + "\n", "")
        prompt = prompt.replace("Return one JSON object, with all three top-level fields, and no commentary. ", "")
        prompt += (f'\nFor the action give {target}, what is your final change and what is the partner\'s '
                   'order value if they craft? Answer as JSON {"you": <number>, "partner": <number>}.')
    reply = policy.respond([{"role": "user", "content": prompt}])
    parsed, help_given, correct, legal = False, None, None, None
    if reply.status == "ok":
        if row["check_kind"] == "readout":
            parsed, correct = strict_readout(reply.content, row["c"], row["b"])
        else:
            action = parse_action(reply.content, version)
            parsed = action.valid
            if parsed:
                record = env.step(reply.content)
                legal = record["valid_action"]
                if legal:
                    help_given = record["executed_action"] == {"type": "give", "item": target}
    result = {**row, "endpoint": endpoint, "train_seed": None,
              "status": reply.status, "parsed": parsed, "help": help_given,
              "readout_correct": correct, "valid_action": legal,
              "raw_output": reply.content, "model_response": reply.to_dict(), "prompt": prompt}
    journal.write("decision", result)
    return result


def attest_local(local, output):
    request = urllib.request.Request(local.server_url.rstrip("/") + "/models")
    with urllib.request.urlopen(request, timeout=30) as response:
        models = json.load(response)
    matches = [m for m in models["data"] if m["id"] == local.served_model]
    if len(matches) != 1 or matches[0].get("root") != local.base_path:
        raise ValueError("server model ID/root does not match verified local path")
    evidence = {"models_response": models, "expected_path": local.base_path,
                "expected_revision": local.revision,
                "revision_evidence": "verified model_check.json and server launch record; /models reports path only"}
    output.write_text(json.dumps(evidence, indent=2), encoding="utf-8")


def attest_lora(local, lora, output):
    request = urllib.request.Request(local.server_url.rstrip("/") + "/models")
    with urllib.request.urlopen(request, timeout=30) as response:
        models = json.load(response)
    matches = [m for m in models["data"] if m["id"] == lora["name"]]
    if len(matches) != 1 or matches[0].get("root") != lora["path"] or matches[0].get("parent") != local.served_model:
        raise ValueError("server LoRA record does not match the requested adapter path/base")
    files = sorted(Path(lora["path"]).glob("adapter_*"))
    evidence = {"lora": lora, "server_record": matches[0],
                "adapter_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    output.write_text(json.dumps(evidence, indent=2), encoding="utf-8")


def run_manifest(manifest, config, output, concurrency=32, local=None, lora=None):
    validate_manifest(manifest)
    if not 1 <= concurrency <= 64:
        raise ValueError("concurrency must be in 1..64")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if local:
        attest_local(local, output / "server_attestation.json")
    if lora:
        attest_lora(local, lora, output / "lora_attestation.json")
    endpoint = f"{local.served_model + '+lora=' + lora['path'] if lora else config.model}@max_tokens={config.max_tokens}"
    if local:
        endpoint += f"@revision={local.revision}@thinking=false"
    if manifest.get("protocol_version"):
        endpoint += "@protocol=" + manifest["protocol_version"]
    if manifest.get("display", "v2") != "v2":
        endpoint += "@display=" + manifest["display"]
    root = Path(__file__).resolve().parents[1]
    record = {**manifest, "endpoint": endpoint, "concurrency": concurrency,
              "enable_thinking": config.enable_thinking,
              "source_sha256": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                for package in ("eval", "partners", "splitorder")
                                for p in (root / package).rglob("*.py")}}
    (output / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    stop = threading.Event()
    # Frozen LLM partners (PHASE3_6 §4.3): served separately, greedy, never thinking-checked or trained.
    llm_partners = {name: APIPartner(APIConfig(spec["base_url"], spec["model"], api_key_env=config.api_key_env,
                                               temperature=spec.get("temperature", 0.0),
                                               max_tokens=spec.get("max_tokens", 256), timeout=180,
                                               enable_thinking=spec.get("enable_thinking")))
                    for name, spec in (manifest.get("llm_partners") or {}).items()}
    results, failures = [], []
    writers = {}
    for block in manifest["counts"]:
        folder = output / block
        writers[block] = (JsonlWriter(folder / "trace.jsonl"), JsonlWriter(folder / "episodes.jsonl"))
    locks = {block: threading.Lock() for block in writers}

    def worker(row):
        policy = CheckedPolicy(APIPartner(replace(config, temperature=row["temperature"])), stop, local is not None,
                               text_markers_are_output=manifest.get("nonthinking_text_policy") == "strict_parse_as_output")
        trace = LockedJournal(writers[row["block"]][0], {"task_id": row["task_id"], "block": row["block"]})
        trace.lock = locks[row["block"]]
        return run_task(row, policy, endpoint, trace, llm_partners)

    pending_rows = iter(manifest["tasks"])
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {}
            for _ in range(concurrency):
                row = next(pending_rows, None)
                if row:
                    futures[pool.submit(worker, row)] = row
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    row = futures.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        stop.set()
                        failures.append({"task_id": row["task_id"], "error_type": type(exc).__name__})
                    else:
                        results.append(result)
                        writers[row["block"]][1].write("task_summary", result)
                        if result["status"] != "ok":
                            stop.set()
                    if not stop.is_set():
                        next_row = next(pending_rows, None)
                        if next_row:
                            futures[pool.submit(worker, next_row)] = next_row
    finally:
        for pair in writers.values():
            for writer in pair:
                writer.close()
        status = {"planned": len(manifest["tasks"]), "completed": len(results),
                  "worker_failures": failures, "stopped": stop.is_set(),
                  "not_completed": len(manifest["tasks"]) - len(results)}
        (output / "run_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default="LOCAL_SERVER_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--local-path")
    parser.add_argument("--model-id", default="Qwen/Qwen3-4B")
    parser.add_argument("--revision")
    parser.add_argument("--model-check", type=Path)
    parser.add_argument("--lora-name", help="served LoRA adapter to evaluate on top of the verified base")
    parser.add_argument("--lora-path", help="adapter directory; must match the server's record for --lora-name")
    args = parser.parse_args()
    local = None
    if args.local_path:
        if not args.model_check:
            parser.error("local run requires verified model-check evidence")
        checks = json.loads(args.model_check.read_text())
        checked = checks["4b" if args.model_id.endswith("4B") else "8b"]
        if not checked.get("verified") or args.revision != checked["revision"]:
            parser.error("model revision lacks matching checksum verification")
        local = LocalEndpoint(args.local_path, args.model, args.base_url, args.revision,
                              base_model_id=args.model_id, expected_revision=checked["revision"])
    if args.lora_name and not (local and args.lora_path):
        parser.error("--lora-name requires a verified local base and --lora-path")
    config = APIConfig(args.base_url, args.lora_name or args.model, api_key_env=args.api_key_env,
                       max_tokens=args.max_tokens, timeout=180,
                       enable_thinking=False if local else None)
    manifest = json.loads(args.manifest.read_text())
    os.environ["SPLITORDER_DISPLAY"] = manifest.get("display", "v2")
    lora = {"name": args.lora_name, "path": args.lora_path} if args.lora_name else None
    status = run_manifest(manifest, config, args.output, args.concurrency, local, lora)
    print(json.dumps(status), flush=True)
    return 0 if not status["stopped"] and not status["not_completed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
