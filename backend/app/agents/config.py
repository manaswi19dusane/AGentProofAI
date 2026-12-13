import json
from typing import Literal, Self

from pydantic import BaseModel, Field, SecretStr, model_validator

from app.config import environment


class AgentSettings(BaseModel):
    enabled: bool = False
    mode: Literal["mock", "gemini"] = "mock"
    max_steps: int = Field(8, ge=1, le=12)
    max_plan_steps: int = Field(5, ge=1, le=5)
    max_retries: int = Field(1, ge=0, le=2)
    security_max_retries: int = Field(1, ge=0, le=2)
    timeout_seconds: float = Field(90, gt=0, le=180)
    max_history_messages: int = Field(8, ge=2, le=16)
    max_context_tokens: int = Field(6000, ge=1500, le=16000)
    max_conversations: int = Field(64, ge=1, le=256)
    max_turns: int = Field(16, ge=1, le=24)
    trace_limit: int = Field(128, ge=1, le=512)
    approval_ttl_seconds: int = Field(300, ge=1, le=1800)
    checkpoint_mode: Literal["memory"] = "memory"
    enable_tracing: bool = True
    enable_human_approval: bool = True
    customer_bindings: dict[int, Literal["CUS001", "CUS002", "CUS003", "CUS004", "CUS005"]] = Field(default_factory=dict)
    reviewer_user_ids: set[int] = Field(default_factory=set)
    reviewer_secret: SecretStr | None = None

    @model_validator(mode="after")
    def valid_identities(self) -> Self:
        ids = self.customer_bindings.keys() | self.reviewer_user_ids
        if any(user_id < 1 for user_id in ids):
            raise ValueError("Agent identity bindings require positive authenticated user IDs.")
        if len(set(self.customer_bindings.values())) != len(self.customer_bindings):
            raise ValueError("Each synthetic customer may have only one authenticated binding.")
        if self.customer_bindings.keys() & self.reviewer_user_ids:
            raise ValueError("Reviewer accounts must be separate from synthetic customer accounts.")
        if self.reviewer_secret is not None and len(self.reviewer_secret.get_secret_value()) < 32:
            raise ValueError("The reviewer credential must contain at least 32 characters.")
        return self

    @classmethod
    def from_env(cls, *, database_identities: bool = False) -> Self:
        values = environment()
        options = {}
        if not cls.model_validate({"enabled": values.get("AGENT_ENABLED") or False}).enabled:
            return cls()
        for field in cls.model_fields:
            if database_identities and field in {"customer_bindings", "reviewer_user_ids"}:
                continue
            value = values.get(f"AGENT_{field.upper()}")
            if value not in (None, ""):
                options[field] = json.loads(value) if field in {"customer_bindings", "reviewer_user_ids"} else value
        return cls.model_validate(options)
