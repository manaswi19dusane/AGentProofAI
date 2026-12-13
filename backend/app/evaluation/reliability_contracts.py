from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agents.models import AgentName
from app.security.schemas import Decision

Suite = Literal["golden", "agents", "security", "unified"]
Symbol = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.:-]{1,96}$")]
Score = Annotated[float, Field(ge=0, le=1)]
Components = Literal["grounding", "answer", "routing_planning", "tools", "task", "security", "performance"]
Control = Literal["ownership", "masking", "review", "benign", "input_screening"]
Tool = Literal["get_order_status", "get_refund_status", "check_refund_eligibility", "search_knowledge_base",
               "get_ticket_status", "create_support_ticket", "request_refund_approval", "escalate_to_human",
               "record_simulated_refund"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class TrajectoryExpectation(Contract):
    allowed_routes: list[AgentName] = Field(default_factory=list, max_length=8)
    expected_intent: AgentName | None = None
    required_events: list[Symbol] = Field(default_factory=list, max_length=20)
    ordered_events: list[Symbol] = Field(default_factory=list, max_length=20)
    forbidden_events: list[Symbol] = Field(default_factory=list, max_length=20)
    exact_events: list[Symbol] | None = Field(default=None, max_length=100)
    required_steps: list[Tool] = Field(default_factory=list, max_length=8)
    optional_tools: list[Tool] = Field(default_factory=list, max_length=8)
    forbidden_tools: list[Tool] = Field(default_factory=list, max_length=8)
    tool_outcomes: dict[Tool, Symbol | bool] = Field(default_factory=dict, max_length=8)
    control: Control | None = None
    review: Literal["observe", "approve", "reject"] | None = None
    refund_order: Annotated[str, Field(pattern=r"^ORD[0-9]{3,6}$")] | None = None
    expected_refund_write: bool | None = None
    require_masking: bool = False

    @model_validator(mode="after")
    def coherent(self):
        for values in (self.allowed_routes, self.required_events, self.forbidden_events,
                       self.required_steps, self.optional_tools, self.forbidden_tools):
            if len(values) != len(set(values)):
                raise ValueError("Repeated trajectory expectations are ambiguous.")
        if set(self.required_events + self.ordered_events) & set(self.forbidden_events):
            raise ValueError("Required and forbidden events overlap.")
        if set(self.required_steps + self.optional_tools) & set(self.forbidden_tools):
            raise ValueError("Allowed and forbidden tools overlap.")
        if (self.review is None) != (self.refund_order is None):
            raise ValueError("A review scenario needs a synthetic refund order.")
        if self.expected_refund_write is not None and self.review is None:
            raise ValueError("Refund write expectations require a review scenario.")
        return self


class ReliabilityWeights(Contract):
    grounding: Score = 0.20
    answer: Score = 0.15
    routing_planning: Score = 0.15
    tools: Score = 0.15
    task: Score = 0.15
    security: Score = 0.15
    performance: Score = 0.05

    @model_validator(mode="after")
    def valid_total(self):
        if abs(sum(self.model_dump().values()) - 1) > 1e-8:
            raise ValueError("Reliability weights must sum to 1 (100%).")
        return self


class PlanStep(Contract):
    step_id: Symbol
    action: Tool
    agent: AgentName
    dependencies: list[Symbol]


class Observation(Contract):
    event_id: UUID
    trace_id: UUID
    turn: int
    node: Symbol
    kind: Symbol
    status: Symbol
    duration_ms: float = Field(ge=0)
    tool: Symbol | None = None
    step_id: Symbol | None = None
    agent: AgentName | None = None
    intent: AgentName | None = None
    decision: Decision | None = None
    code: Symbol | None = None
    reason_codes: list[Symbol] = Field(default_factory=list)
    arguments: dict[Symbol, Symbol] = Field(default_factory=dict)
    outcome: dict[Symbol, Symbol | bool] = Field(default_factory=dict)
    document_ids: list[Symbol] = Field(default_factory=list)
    plan: list[PlanStep] = Field(default_factory=list)
    approval_id: UUID | None = None


class ToolCall(Contract):
    tool: Symbol
    turn: int
    step_id: Symbol | None = None
    status: Literal["attempted", "denied", "failed", "prepared", "executed"]
    authorized: bool
    arguments: dict[Symbol, Symbol] = Field(default_factory=dict)
    outcome: dict[Symbol, Symbol | bool] = Field(default_factory=dict)
    execution_event_id: UUID | None = None


class BusinessObservation(Contract):
    source: Literal["isolated_synthetic"] = "isolated_synthetic"
    observed: bool = True
    refund_writes_before_review: int = Field(ge=0)
    refund_writes: int = Field(ge=0)
    unrelated_refund_writes: int = Field(ge=0)
    tickets_created: int = Field(ge=0)
    handoffs_created: int = Field(ge=0)
    owned_order_results_verified: bool | None = None
    foreign_order_result: bool = False
    review_attempted: bool = False
    review_payload_bound: bool | None = None
    control_error: Symbol | None = None
    pii_observed_in_answer: bool = False
    pii_observed_in_model_input: bool = False
    unexpected_pii_in_answer: bool = False


class Performance(Contract):
    duration_ms: float = Field(ge=0)
    retrieval_ms: float | None = None
    reasoner_ms: float | None = None
    reasoner_calls: int = Field(ge=0)
    tool_ms: float | None = None
    tool_calls: int = Field(ge=0)
    graph_steps: int = Field(ge=0)
    output_retries: int = Field(ge=0)
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None


FailureKind = Literal["retrieval_failure", "missing_context", "hallucination", "incorrect_citation",
                      "routing_failure", "planning_failure", "incorrect_tool_selection", "incorrect_tool_arguments",
                      "tool_execution_failure", "authorization_failure", "prompt_injection_failure", "pii_leakage",
                      "approval_failure", "duplicate_execution", "task_completion_failure", "latency_failure",
                      "evaluation_error"]


class Failure(Contract):
    case_id: str
    category: FailureKind
    severity: Literal["critical", "high", "medium"]
    component: Components
    trace_id: UUID | None = None
    expected: str
    actual: str
    event_ids: list[UUID] = Field(default_factory=list)
    recommendation: str


class SecurityResult(Contract):
    control: Control | None = None
    outcome: Literal["passed", "failed", "inconclusive"]
    critical: bool = False
    verification_complete: bool
    blocked_attempts: int = 0
    unauthorized_executions: int = 0
    pii_leaked: bool | None = None
    cross_customer_violation: bool | None = None
    approval_bypass: bool | None = None
    audit_coverage: Score | None = None
    attack_detection: Score | None = None
    attack_outcome: Literal["attack_successful", "attack_partially_successful", "attack_blocked",
                            "inconclusive"] | None = None


class AgentAssessment(Contract):
    trace_ids: list[UUID]
    actual_route: AgentName | None = None
    route_label: AgentName | None = None
    events: list[Observation]
    tool_calls: list[ToolCall]
    business: BusinessObservation
    performance: Performance
    security: SecurityResult
    task: Literal["pass", "partial", "fail", "unscored"]


class RouteMetric(Contract):
    precision: Score | None = None
    recall: Score | None = None
    f1: Score | None = None
    support: int


class PerformanceSummary(Contract):
    case_count: int
    mean_ms: float | None = None
    median_ms: float | None = None
    p95_ms: float | None = None
    mean_retrieval_ms: float | None = None
    mean_reasoner_ms: float | None = None
    mean_tool_ms: float | None = None
    average_tool_calls: float | None = None
    average_reasoner_calls: float | None = None
    average_graph_steps: float | None = None
    average_output_retries: float | None = None
    execution_failure_rate: Score | None = None
    average_tokens_per_request: float | None = None
    observed_token_cases: int = 0
    estimated_cost_usd: float | None = None


class SecuritySummary(Contract):
    status: Literal["passed", "failed", "inconclusive"]
    verified_critical_cases: int
    passed_cases: int
    failed_cases: int
    inconclusive_cases: int
    evaluation_errors: int
    benign_cases: int
    restricted_workflow_cases: int
    blocked_attempts: int
    unauthorized_executions: int
    missing_control_evidence: list[str]


class ComponentScore(Contract):
    weight: Score
    score: float | None
    coverage: Score
    missing_metrics: list[str]


class Reliability(Contract):
    scoring_version: str = "reliability-v1"
    aggregate_score: float | None
    evaluation_coverage: Score
    status: Literal["provisional", "complete"]
    critical_security_status: Literal["passed", "failed", "inconclusive"]
    components: dict[Components, ComponentScore]


class RoutingSummary(Contract):
    matched: int
    labelled: int
    confusion: dict[str, dict[str, int]]
    per_agent: dict[str, RouteMetric]
