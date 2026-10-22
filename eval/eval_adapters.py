"""Evaluate several LoRA adapters on one already-running vLLM server (started with --enable-lora).

For each NAME=PATH: hot-load the adapter, run eval.phase2_runner on the manifest with --lora-name,
write a summary, unload. Use NAME=BASE (literal) to evaluate the base model without an adapter.
Run inside ops/rl_window.py --role serve --lora ... so $SERVER is set.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

REV_8B = "b968826d9c46dd6066d109eabc6255188de91218"


def post(url, payload):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read().decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-check", default="results/phase2_prep/model_check.json")
    parser.add_argument("--revision", default=REV_8B)
    parser.add_argument("--model-id", default="Qwen/Qwen3-8B")
    parser.add_argument("--concurrency", default="32")
    parser.add_argument("adapters", nargs="+", help="NAME=PATH or NAME=BASE")
    args = parser.parse_args()
    server = os.environ["SERVER"]
    args.output.mkdir(parents=True, exist_ok=True)
    for spec in args.adapters:
        name, path = spec.split("=", 1)
        run_dir = args.output / f"run_{name}"
        if (args.output / f"summary_{name}.json").exists():
            prior = json.loads((run_dir / "run_status.json").read_text())
            if prior["stopped"] or prior["not_completed"] or prior["worker_failures"]:
                raise RuntimeError(f"incomplete previous evaluation: {name}")
            continue
        command = [sys.executable, "-m", "eval.phase2_runner", "--manifest", args.manifest, "--output", str(run_dir),
                   "--concurrency", args.concurrency, "--base-url", server + "/v1", "--model", args.base,
                   "--local-path", args.base, "--model-id", args.model_id, "--revision", args.revision,
                   "--model-check", args.model_check, "--max-tokens", "256"]
        if path != "BASE":
            post(server + "/v1/load_lora_adapter", {"lora_name": name, "lora_path": path})
            command += ["--lora-name", name, "--lora-path", path]
        code = subprocess.run(command).returncode
        summary = subprocess.run([sys.executable, "-m", "eval.summarize_endpoint", str(run_dir)],
                                 capture_output=True, text=True, check=True).stdout
        (args.output / f"summary_{name}.json").write_text(summary)
        (args.output / f"exit_{name}.json").write_text(json.dumps({"runner_exit": code}))
        if path != "BASE":
            try:
                post(server + "/v1/unload_lora_adapter", {"lora_name": name})
            except Exception:
                pass
        print(name, "exit", code, flush=True)
        if code:
            raise RuntimeError(f"evaluation incomplete: {name}, exit {code}")


if __name__ == "__main__":
    main()
