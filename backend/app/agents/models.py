from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.rag.models import Citation

AgentName = Literal["knowledge_agent", "order_agent", "refund_agent", "technical_agent",
                    "ticket_agent", "escalation_agent", "clarification", "direct_response"]
ToolName = Literal["get_order_status", "get_refund_status", "check_refund_eligibility",
                   "search_knowledge_base", "create_support_ticket", "get_ticket_status",
                   "request_refund_approval", "escalate_to_human"]
ExecutionStatus = Literal["completed", "clarification", "pending_approval", "rejected", "escalated", "denied"]


class AgentError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.status = code, status


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ChatRequest(StrictModel):
    message: str = Field(min_length=1, max_length=1200)
    conversation_id: UUID | None = None


class ApprovalRequest(StrictModel):
    conversation_id: UUID
    approval_id: UUID
    decision: Literal["approve", "reject"]


class PendingAction(StrictModel):
    approval_id: UUID
    conversation_id: UUID
    action_summary: str
    approval_status: Literal["pending"] = "pending"
    order_id: str
    expires_at: datetime


class CompletedAction(StrictModel):
    name: ToolName | Literal["record_simulated_refund"]
    reference: str | None
    outcome: Literal["executed", "existing", "simulated"]


class AgentResponse(StrictModel):
    request_id: UUID
    conversation_id: UUID
    answer: str
    ticket_category: str | None
    classifier_score: float | None = None
    selected_agent: AgentName
    execution_status: ExecutionStatus
    citations: list[Citation]
    completed_actions: list[CompletedAction]
    pending_actions: list[PendingAction]
    requires_human_approval: bool
    approval_id: UUID | None = None
    approval_status: Literal["pending", "approved", "rejected"] | None = None
    requires_escalation: bool
    escalation_reason: str | None = None
    trace_id: UUID
    latency_ms: float
    token_usage: dict[str, int] | None = None
    execution_mode: Literal["mock", "gemini"]


class AgentHealth(StrictModel):
    status: Literal["ready", "unverified", "degraded"]
    llm: Literal["mock", "not_configured", "configured_not_checked"]
    execution_mode: Literal["mock", "gemini"]
    checkpoint: Literal["memory"]
    survives_restart: Literal[False]
    approvals_available: bool
    tracing: bool
    tools: Literal["synthetic_local", "database"]
    rag: dict


class RouteDecision(StrictModel):
    intent: str = Field(min_length=1, max_length=60)
    selected_agent: AgentName
    secondary_intents: list[AgentName] = Field(max_length=3)
    requires_planning: bool
    routing_summary: str = Field(min_length=1, max_length=180)


class PlanAction(StrictModel):
    step_id: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]{0,19}$")
    action: ToolName
    dependencies: list[str] = Field(max_length=4)


class PlanDraft(StrictModel):
    steps: list[PlanAction] = Field(min_length=1, max_length=5)
