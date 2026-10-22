"""CPU-only OpenAI-compatible transport, with explicit error outcomes.

Credentials are read at call time from an environment variable. No retries,
redirect following, hidden format repair, response_format constraint, or fallback
model is used. Transport failures are not agent decisions and must not be scored
as wait actions. Empty content stays empty; separate reasoning is preserved.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class APIConfig:
    base_url: str
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 256
    timeout: float = 60.0
    allow_insecure_http: bool = False
    enable_thinking: bool | None = None

    def __post_init__(self) -> None:
        parts = urllib.parse.urlsplit(self.base_url)
        if (parts.scheme not in {"http", "https"} or not parts.hostname
                or parts.username or parts.password or parts.query or parts.fragment):
            raise ValueError("base_url must be an HTTP(S) endpoint without credentials or query")
        if (parts.scheme == "http" and parts.hostname not in {"localhost", "127.0.0.1", "::1"}
                and not self.allow_insecure_http):
            raise ValueError("non-loopback HTTP requires explicit allow_insecure_http")
        if not self.model or not self.api_key_env:
            raise ValueError("model and api_key_env must be explicit")
        if not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be finite and in [0, 2]")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be positive and finite")


@dataclass(frozen=True)
class APIReply:
    status: str
    content: str | None
    reasoning_content: str | None
    requested_model: str
    returned_model: str | None
    finish_reason: str | None
    usage: dict[str, Any] | None
    response_id: str | None
    http_status: int | None
    error_type: str | None
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class APIPartner:
    def __init__(self, config: APIConfig):
        self.config = config
        self._opener = urllib.request.build_opener(_NoRedirect())

    def respond(self, messages: list[dict[str, str]]) -> APIReply:
        cfg = self.config
        start = time.monotonic()

        def reply(status, content=None, reasoning=None, returned=None, finish=None,
                  usage=None, response_id=None, http_status=None, error=None):
            return APIReply(status, content, reasoning, cfg.model, returned, finish,
                            usage, response_id, http_status, error, time.monotonic() - start)

        key = os.environ.get(cfg.api_key_env, "").strip()
        if not key:
            return reply("configuration_error", error="missing_api_key")
        if any(c in key for c in "\r\n"):
            return reply("configuration_error", error="invalid_api_key")
        payload = {"model": cfg.model, "messages": messages,
                   "temperature": cfg.temperature, "max_tokens": cfg.max_tokens, "stream": False}
        if cfg.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": cfg.enable_thinking}
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        request = urllib.request.Request(
            cfg.base_url.rstrip("/") + "/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
        )
        http_status = None
        try:
            with self._opener.open(request, timeout=cfg.timeout) as response:
                http_status = response.status
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            # Error bodies and exception strings can contain credentials. Never log them.
            code = exc.code
            exc.close()
            return reply("http_error", http_status=code, error="HTTPError")
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            return reply("transport_error", error=type(exc).__name__)
        except (ValueError, UnicodeError) as exc:
            return reply("response_error", http_status=http_status, error=type(exc).__name__)
        try:
            choices = data["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("expected_single_choice")
            choice = choices[0]
            message = choice["message"]
            if "content" not in message:
                raise ValueError("missing_content_field")
            content, reasoning = message["content"], message.get("reasoning_content")
            if content is not None and not isinstance(content, str):
                raise ValueError("content_not_text")
            if reasoning is not None and not isinstance(reasoning, str):
                raise ValueError("reasoning_not_text")
            returned, response_id, finish = data.get("model"), data.get("id"), choice.get("finish_reason")
            if any(value is not None and not isinstance(value, str) for value in (returned, response_id, finish)):
                raise ValueError("invalid_response_metadata")
            usage = data.get("usage")
            if usage is not None and not isinstance(usage, dict):
                raise ValueError("invalid_usage")
        except (KeyError, TypeError, ValueError, AttributeError):
            return reply("response_error", http_status=http_status, error="invalid_completion_schema")
        return reply("ok", content=content, reasoning=reasoning, returned=returned,
                     finish=finish, usage=usage, response_id=response_id, http_status=http_status)
