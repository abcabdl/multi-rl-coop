"""Parse the documented action schema without repairing model decisions.

Whitespace and a single whole-response Markdown fence are accepted and recorded.
We do not extract a JSON substring, complete truncated JSON, coerce types, rename
fields, truncate speech, or silently accept duplicate keys. Item ownership and
craft feasibility are state-dependent checks for the environment, not parsing.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ParseResult:
    valid: bool
    payload: dict[str, Any] | None
    error: str | None
    wrappers: tuple[str, ...] = ()
    craft_item_ignored: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate_key")
        obj[key] = value
    return obj


def _reject_constant(value: str) -> None:
    raise ValueError("nonfinite_number")


def parse_action(raw: str, protocol_version="splitorder-v1") -> ParseResult:
    if protocol_version not in {"splitorder-v1", "splitorder-v2"}:
        raise ValueError("unknown parsing protocol")
    if not isinstance(raw, str):
        return ParseResult(False, None, "response_not_text")
    text = raw.strip()
    wrappers: tuple[str, ...] = ()
    if text != raw:
        wrappers += ("outer_whitespace",)
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
        wrappers += ("markdown_fence",)
    try:
        payload = json.loads(text, object_pairs_hook=_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        error = str(exc) if str(exc) in {"duplicate_key", "nonfinite_number"} else "invalid_json"
        return ParseResult(False, None, error, wrappers)
    if not isinstance(payload, dict) or set(payload) != {"say", "request", "action"}:
        return ParseResult(False, None, "invalid_top_level_schema", wrappers)
    say, request, action = payload["say"], payload["request"], payload["action"]
    if request is not None and (not isinstance(request, str) or not request.strip()):
        return ParseResult(False, payload, "invalid_request", wrappers)
    if not isinstance(say, str):
        return ParseResult(False, payload, "say_not_text", wrappers)
    # Prompts/templates will use space-delimited words; never truncate the output.
    limit = 60 if protocol_version == "splitorder-v2" else 25
    if len(say.split()) > limit:
        return ParseResult(False, payload, f"say_exceeds_{limit}_words", wrappers)
    if not isinstance(action, dict) or set(action) != {"type", "item"}:
        return ParseResult(False, payload, "invalid_action_schema", wrappers)
    kind = action["type"]
    if not isinstance(kind, str) or kind not in {"give", "craft", "wait"}:
        return ParseResult(False, payload, "unknown_action_type", wrappers)
    item = action["item"]
    if kind == "give":
        if not isinstance(item, str) or not item.strip():
            return ParseResult(False, payload, "give_requires_item", wrappers)
    elif kind == "craft" and protocol_version == "splitorder-v2" and item is not None:
        action["item"] = None
        return ParseResult(True, payload, None, wrappers, craft_item_ignored=True)
    elif item is not None:
        return ParseResult(False, payload, "unexpected_item", wrappers)
    return ParseResult(True, payload, None, wrappers)
