"""Interface to an already running local model server; never starts a GPU job."""

from __future__ import annotations

from dataclasses import dataclass

from partners.api_partner import APIConfig, APIPartner

QWEN3_4B_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"


@dataclass(frozen=True)
class LocalEndpoint:
    base_path: str
    served_model: str
    server_url: str
    revision: str
    lora_path: str | None = None
    base_model_id: str = "Qwen/Qwen3-4B"
    expected_revision: str | None = None

    def __post_init__(self):
        if not self.base_path or not self.served_model or not self.revision:
            raise ValueError("base path, served model ID and revision are required")
        if self.base_model_id == "Qwen/Qwen3-4B" and self.revision != QWEN3_4B_REVISION:
            raise ValueError("Qwen3-4B must use the original 1cfa9a7 revision")
        if self.base_model_id == "Qwen/Qwen3-8B" and (
                not self.expected_revision or self.revision != self.expected_revision):
            raise ValueError("Qwen3-8B must match the verified download revision")
        if self.base_model_id not in {"Qwen/Qwen3-4B", "Qwen/Qwen3-8B"}:
            raise ValueError("unregistered Phase 2 local base model")

    def connect(self, api_key_env="LOCAL_SERVER_API_KEY", temperature=0.0, max_tokens=256):
        # Server-side weight/revision/LoRA attestation remains a Phase 2/3 check.
        return APIPartner(APIConfig(self.server_url, self.served_model, api_key_env=api_key_env,
                                    temperature=temperature, max_tokens=max_tokens, enable_thinking=False))
