from contextvars import ContextVar
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field


class Decision(StrEnum):
    ALLOW = "allow"
    SANITIZE = "sanitize"
    BLOCK = "block"
    ESCALATE = "escalate"


class Severity(StrEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Finding(BaseModel):
    decision: Decision
    severity: Severity = Severity.INFO
    reason_codes: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


request_id: ContextVar[UUID | None] = ContextVar("security_request_id", default=None)
