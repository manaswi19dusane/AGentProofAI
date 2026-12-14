from typing import Literal
from uuid import UUID

from pydantic import Field

from app.evaluation.schemas import DatasetInfo, Metric, Strict

Severity = Literal["critical", "high", "medium"]
Domain = Literal["rag", "llm", "agents", "security", "performance", "evaluation"]
Confidence = Literal["low", "medium", "high"]


class AnalysisOptions(Strict):
    token_budget: int | None = Field(None, gt=0)


class Evidence(Strict):
    case_id: str
    target: Literal["rag", "agent"]
    trace_id: UUID | None = None
    event_ids: list[UUID] = Field(default_factory=list)
    signals: dict[str, float] = Field(default_factory=dict)


class Finding(Strict):
    finding_id: str
    component: str
    category: str
    severity: Severity
    agent: str | None
    tool: str | None
    configuration_version: str
    occurrences: int
    affected_cases: int
    frequency_over_run: float
    observation: str
    evidence: list[Evidence]


class Hypothesis(Strict):
    cause: str
    alternatives: tuple[str, ...]
    confidence: Confidence
    verification: str


class Recommendation(Strict):
    finding_id: str
    domain: Domain
    priority: Literal["urgent_review", "high", "normal"]
    hypothesis: Hypothesis
    actions: tuple[str, ...]


class MetricObservation(Metric):
    state: Literal["measured", "partial", "failed", "missing", "inconclusive"]


class PromptRevision(Strict):
    prompt_id: str
    version: str
    target: Literal["policy_generation", "agent_routing", "agent_planning"]
    instruction: str


class ConfigChange(Strict):
    key: Literal["run_options.top_k", "rag.max_context_tokens"]
    previous: int
    proposed: int


class Candidate(Strict):
    candidate_id: str
    schema_version: Literal[1] = 1
    status: Literal["proposed"] = "proposed"
    evaluation_run_id: UUID
    dataset_version: str
    dataset_fingerprint: str
    baseline_configuration_version: str
    finding_ids: list[str]
    verification: str
    changes: list[ConfigChange] = Field(default_factory=list)
    prompt_revision: PromptRevision | None = None


class EvolutionReport(Strict):
    schema_version: Literal[1] = 1
    analysis_id: str
    run_id: UUID
    dataset: DatasetInfo
    run_status: str
    configuration_version: str
    baseline: dict
    case_count: int
    completed_cases: int
    failed_cases: int
    inconclusive_cases: int
    security_status: str | None
    reliability_score: float | None
    reliability_coverage: float | None
    token_budget: int | None
    metrics: dict[str, MetricObservation]
    findings: list[Finding]
    recommendations: list[Recommendation]
    candidates: list[Candidate]
