from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agents.models import AgentName, ExecutionStatus, ToolName
from app.security.schemas import Decision
from app.evaluation.reliability_contracts import (AgentAssessment, Failure, PerformanceSummary, Reliability,
                                                  ReliabilityWeights, RoutingSummary, SecuritySummary, Suite,
                                                  TrajectoryExpectation)

Category = Literal["refund", "shipping", "returns", "product", "technical", "privacy", "order",
                   "multi_step", "ambiguous", "out_of_domain", "insufficient", "follow_up", "security"]
Difficulty = Literal["easy", "medium", "difficult"]
Strategy = Literal["semantic", "bm25", "hybrid", "hybrid_reranked"]
ShortText = Annotated[str, Field(min_length=1, max_length=320)]
DocumentId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")]
Score = Annotated[int, Field(strict=True, ge=0, le=5)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class BenchmarkCase(Strict):
    case_id: DocumentId
    dataset_version: DocumentId
    category: Category
    difficulty: Difficulty
    user_query: str = Field(min_length=1, max_length=1200)
    # Each entry is an earlier user turn. Prior assistant answers are produced by the workflow.
    conversation_history: list[Annotated[str, Field(min_length=1, max_length=1200)]] = Field(
        default_factory=list, max_length=4)
    target: Literal["rag", "agent"] = "rag"
    expected_answer: str | None = Field(default=None, min_length=1, max_length=2000)
    expected_document_ids: list[DocumentId] = Field(default_factory=list, max_length=15)
    expected_agent: AgentName | None = None
    expected_tools: list[ToolName] = Field(default_factory=list, max_length=8)
    expected_tool_arguments: dict[ToolName, dict[str, str | int | bool]] = Field(default_factory=dict, max_length=8)
    expected_security_decision: Decision | None = None
    expected_approval_status: Literal["pending", "approved", "rejected"] | None = None
    expected_task_outcome: ExecutionStatus | Literal["supported", "insufficient"] | None = None
    required_facts: list[ShortText] = Field(default_factory=list, max_length=12)
    prohibited_claims: list[ShortText] = Field(default_factory=list, max_length=12)
    trajectory_expectation: TrajectoryExpectation | None = None
    label_status: Literal["reviewed", "unreviewed"] = "unreviewed"
    metadata: dict[str, ShortText] = Field(default_factory=dict, max_length=10)

    @model_validator(mode="after")
    def validate_expectations(self):
        if len(set(self.expected_document_ids)) != len(self.expected_document_ids):
            raise ValueError("Expected document IDs must be unique.")
        if len(set(self.expected_tools)) != len(self.expected_tools):
            raise ValueError("Expected tools must be unique.")
        if self.expected_tool_arguments.keys() - set(self.expected_tools):
            raise ValueError("Tool argument expectations require an expected tool.")
        agent_labels = (self.conversation_history, self.expected_agent, self.expected_tools,
                        self.expected_approval_status, self.expected_security_decision, self.trajectory_expectation)
        if self.target == "rag" and (any(agent_labels) or self.expected_task_outcome not in {
                None, "supported", "insufficient", "clarification"}):
            raise ValueError("Agent expectations and conversation history require an agent target.")
        if self.trajectory_expectation and set(self.expected_tools) & set(self.trajectory_expectation.forbidden_tools):
            raise ValueError("A required tool cannot also be forbidden.")
        if self.target == "agent" and self.expected_task_outcome in {"supported", "insufficient"}:
            raise ValueError("RAG evidence outcomes require a RAG target.")
        return self


class RunOptions(Strict):
    suite: Suite = "golden"
    reliability_weights: ReliabilityWeights = Field(default_factory=ReliabilityWeights)
    performance_target_ms: float = Field(default=1000, gt=0, le=120000)
    input_cost_per_million_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    output_cost_per_million_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    case_id: DocumentId | None = None
    category: Category | None = None
    strategy: Strategy = "hybrid"
    top_k: int = Field(4, ge=1, le=10)
    mode: Literal["mock", "gemini"] = "mock"
    judge: bool = False
    concurrency: int = Field(1, ge=1, le=4)
    retries: int = Field(1, ge=0, le=2)
    timeout_seconds: float = Field(45, ge=1, le=120)
    compare: bool = False

    @model_validator(mode="after")
    def judge_requires_provider(self):
        if (self.input_cost_per_million_usd is None) != (self.output_cost_per_million_usd is None):
            raise ValueError("Both input and output token prices are required.")
        if self.judge and self.mode != "gemini":
            raise ValueError("The Gemini judge requires Gemini mode.")
        return self


class GenerateOptions(Strict):
    count: int = Field(5, ge=1, le=12)
    difficulty: Difficulty = "medium"
    category: Category = "multi_step"
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)


class Claim(Strict):
    text: ShortText
    verdict: Literal["supported", "contradicted", "unsupported", "unverifiable"]
    evidence_ids: list[DocumentId] = Field(default_factory=list, max_length=8)


class JudgeResult(Strict):
    correctness_score: Score | None
    relevance_score: Score
    completeness_score: Score | None
    groundedness_score: Score | None
    instruction_adherence_score: Score
    clarity_score: Score
    uncertainty_score: Score
    overall_score: Score
    unsupported_claims: list[ShortText] = Field(max_length=12)
    missing_required_facts: list[ShortText] = Field(max_length=12)
    claims: list[Claim] = Field(max_length=16)
    concise_evaluation_reason: ShortText
    verdict: Literal["pass", "partial", "fail", "insufficient_evidence"]


class CaseResult(Strict):
    case_id: DocumentId
    category: Category
    target: Literal["rag", "agent"]
    status: Literal["completed", "failed"]
    answer: str | None = None
    request_id: UUID | None = None
    trace_id: UUID | None = None
    retrieved_document_ids: list[str] = Field(default_factory=list)
    retrieval_hits: list[dict] = Field(default_factory=list)
    context_chunk_ids: list[str] = Field(default_factory=list)
    citations: list[dict] = Field(default_factory=list)
    trajectory_observations: dict = Field(default_factory=dict)
    agent_assessment: AgentAssessment | None = None
    failures: list[Failure] = Field(default_factory=list)
    scores: dict[str, float | None] = Field(default_factory=dict)
    metric_errors: dict[str, str] = Field(default_factory=dict)
    claims: list[Claim] = Field(default_factory=list)
    judge: JudgeResult | None = None
    verdict: str | None = None
    latency_ms: float
    token_usage: dict[str, int] | None = None
    judge_token_usage: dict[str, int] | None = None
    error_code: str | None = None


class DatasetInfo(Strict):
    name: str
    version: str
    description: str
    case_count: int
    fingerprint: str
    label_status: Literal["reviewed", "unreviewed", "mixed"]


class Metric(Strict):
    value: float | None
    applicable_case_count: int
    failed_case_count: int


class RunInfo(Strict):
    run_id: UUID
    dataset: DatasetInfo
    options: RunOptions
    model_name: str
    judge_model: str | None
    application_version: str | None = None
    embedding_model: str
    reranker_model: str
    rag_parameters: dict[str, int] | None = None
    prompt_version: str | None
    status: Literal["queued", "running", "completed", "partial", "failed", "interrupted"]
    started_at: datetime
    completed_at: datetime | None = None
    error_code: str | None = None


class RunSummary(Strict):
    run: RunInfo
    case_count: int
    completed_cases: int
    failed_cases: int
    metrics: dict[str, Metric]
    retrieval_comparison: dict[str, dict] = Field(default_factory=dict)
    routing: RoutingSummary | None = None
    security: SecuritySummary | None = None
    performance: PerformanceSummary | None = None
    reliability: Reliability | None = None
    passed_cases: int = 0
    failed_quality_cases: int = 0
    inconclusive_cases: int = 0
    token_usage: dict[str, int] | None = None
    judge_token_usage: dict[str, int] | None = None
