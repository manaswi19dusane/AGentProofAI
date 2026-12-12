from typing import Literal, TypedDict

from app.agents.models import AgentName, ExecutionStatus, ToolName


class TurnMessage(TypedDict):
    role: Literal["user", "assistant"]
    text: str


class PlanStep(TypedDict):
    step_id: str
    action: ToolName
    agent: AgentName
    dependencies: list[str]
    args: dict


class ToolResult(TypedDict):
    action: ToolName | Literal["record_simulated_refund"]
    output: dict


class AgentState(TypedDict, total=False):
    # Identity and reviewer proof are provided in Runtime, never in checkpoints.
    message: str
    input_flags: list[str]
    blocked_input: bool
    history: list[TurnMessage]
    order_context: str | None
    evidence_context: list[str]
    category: str | None
    classifier_score: float | None
    selected_agent: AgentName
    intent: str
    plan: list[PlanStep]
    step_index: int
    results: list[ToolResult]
    completed_actions: list[dict]
    pending: dict | None
    approval_status: str | None
    evidence: list[dict]
    response_evidence: list[dict]
    policy_draft: dict | None
    citations: list[dict]
    warnings: list[str]
    answer: str
    escalation_reason: str | None
    execution_status: ExecutionStatus
    done: bool
