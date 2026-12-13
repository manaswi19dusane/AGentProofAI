from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.security.schemas import Finding

Mode = Literal["semantic", "keyword", "hybrid"]
EvidenceStatus = Literal["supported", "insufficient", "clarification"]


class DocumentMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)
    document_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
    title: str = Field(min_length=1)
    category: str = Field(min_length=1)
    version: str = Field(min_length=1)
    source: str
    effective_date: date | None = None


class Chunk(DocumentMetadata):
    chunk_id: str
    content: str = Field(min_length=1)
    content_hash: str


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=1200)
    retrieval_mode: Mode = "hybrid"
    top_k: int | None = Field(None, ge=1, le=20)
    enable_reranking: bool | None = None
    category: str | None = Field(None, min_length=1, max_length=100)
    document_id: str | None = Field(None, min_length=1, max_length=80)

    @field_validator("query", mode="before")
    @classmethod
    def strip_query(cls, value):
        return value.strip() if isinstance(value, str) else value


class Hit(BaseModel):
    chunk: Chunk
    semantic_rank: int | None = None
    bm25_rank: int | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None


class Retrieval(BaseModel):
    request_id: str
    mode: Mode
    chunks: list[Hit]
    reranking: Literal["applied", "disabled", "unavailable", "no_candidates"]
    latency_ms: float
    security_findings: list[Finding] = Field(default_factory=list)


class CitationRef(BaseModel):
    document_id: str
    chunk_id: str


class Citation(CitationRef):
    title: str
    source: str


class ModelAnswer(BaseModel):
    answer: str = Field(min_length=1, max_length=5000)
    citations: list[CitationRef] = Field(max_length=20)
    evidence_status: EvidenceStatus
    requires_escalation: bool
    escalation_reason: str | None


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    evidence_status: EvidenceStatus
    requires_escalation: bool
    escalation_reason: str | None
    retrieval_mode: Mode
    retrieval: Retrieval
    generation_latency_ms: float | None
    context_token_estimate: int
    token_usage: dict[str, int] | None
    generation_provider: str
    latency_ms: float


class RagError(Exception):
    def __init__(self, code: str, message: str, status: int = 503):
        super().__init__(message)
        self.code = code
        self.status = status
