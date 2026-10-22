"""One synthetic completion per model, NOT a SplitOrder qualification run.

Run from coop/v2 with an API key already in the named environment variable:
python3 -m eval.probe_api --base-url URL --models MODEL1 MODEL2 --output NEW.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import socket
from datetime import datetime, timezone
from pathlib import Path

from eval.journal import JsonlWriter
from partners.api_partner import APIConfig, APIPartner
from splitorder.parse import parse_action


PROBE_PROMPT = 'Return exactly this JSON object and no other text: {"say":"","request":null,"action":{"type":"wait","item":null}}'


def probe(base_url: str, models: list[str], output: Path,
          api_key_env: str = "OPENAI_API_KEY", timeout: float = 60.0) -> int:
    failures = 0
    with JsonlWriter(output) as log:
        for model in models:
            config = APIConfig(base_url, model, api_key_env=api_key_env, max_tokens=128, timeout=timeout)
            response = APIPartner(config).respond([{"role": "user", "content": PROBE_PROMPT}])
            parsed = parse_action(response.content) if response.status == "ok" else None
            passed = bool(parsed and parsed.valid and parsed.payload == {"say": "", "request": None, "action": {"type": "wait", "item": None}})
            log.write("api_connectivity_probe", {
                "purpose": "transport_only_not_qualification",
                "utc": datetime.now(timezone.utc).isoformat(),
                "host": socket.gethostname(), "base_url": base_url,
                "temperature": config.temperature, "max_tokens": config.max_tokens,
                "prompt": PROBE_PROMPT,
                "prompt_sha256": hashlib.sha256(PROBE_PROMPT.encode()).hexdigest(),
                "response": response.to_dict(),
                "parse": parsed.to_dict() if parsed else None,
                "exact_action_pass": passed,
            })
            failures += not passed
    return int(bool(failures))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return probe(args.base_url, args.models, args.output, args.api_key_env, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
