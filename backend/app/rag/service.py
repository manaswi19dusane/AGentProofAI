import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Callable
from uuid import uuid4

from app.rag.config import KNOWLEDGE, Settings
from app.rag.context import build_context
from app.rag.models import AskResponse, Chunk, Citation, Hit, Mode, ModelAnswer, RagError, Retrieval, SearchRequest
from app.rag.providers import CrossEncoderReranker, Embedder, Gemini, GroundedLLM, Reranker, SentenceEmbedder
from app.security.guardrails import input_screen, policy_output, screen_evidence
from app.security.pii_detector import policy_text
from app.security.schemas import Decision, Finding, Severity

logger = logging.getLogger("agentproof.rag")


def elapsed(start: float) -> float:
    return (perf_counter() - start) * 1000


@dataclass
class Trace:
    request_id: str
    mode: Mode
    retrieved: list[dict] = field(default_factory=list)
    selected_evidence: list[str] = field(default_factory=list)
    reranking: str | None = None
    retrieval_ms: float | None = None
    generation_ms: float | None = None
    token_usage: dict[str, int] | None = None
    error: str | None = None
    security_findings: list[Finding] = field(default_factory=list)


def log_trace(trace: Trace) -> None:
    logger.info("rag_trace %s", json.dumps(asdict(trace), separators=(",", ":"), default=lambda finding: finding.model_dump(mode="json")))


class RagService:
    def __init__(self, settings: Settings, *, embedder: Embedder | None = None,
                 reranker: Reranker | None = None, llm: GroundedLLM | None = None,
                 store=None, trace_sink: Callable[[Trace], None] = log_trace):
        self.settings = settings
        self.embedder = embedder if embedder is not None else SentenceEmbedder(
            settings.embedding_model, settings.query_prefix)
        self.reranker = reranker if reranker is not None else CrossEncoderReranker(settings.reranker_model)
        self.llm = llm if llm is not None else Gemini(settings)
        self.trace_sink = trace_sink
        self._store = store
        self._snapshot: list[Chunk] | None = None
        self._keywords = None
        self._lock = RLock()

    @property
    def store(self):
        if self._store is None:
            from app.rag.store import VectorStore

            self._store = VectorStore(self.settings)
        return self._store

    def close(self) -> None:
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None

    def ingest(self, root: Path = KNOWLEDGE) -> dict[str, int]:
        from app.rag.ingest import load_chunks

        chunks = load_chunks(root, self.settings.chunk_size, self.settings.chunk_overlap)
        accepted = [chunk for chunk in chunks if screen_evidence(chunk)[0] is not None]
        quarantined = len(chunks) - len(accepted)
        if quarantined:
            logger.warning("rag_ingest_quarantined chunks=%d", quarantined)
        with self._lock:
            return self.store.replace(accepted, self.embedder)

    def health(self) -> dict:
        count = None
        qdrant, index = "available", "unknown"
        try:
            with self._lock:
                count = len(self.store.snapshot())
            index = "ready" if count else "empty"
        except RagError as exc:
            if exc.code == "index_incompatible":
                index = "incompatible"
            else:
                qdrant = "unavailable"
        except Exception:
            qdrant = "unavailable"
        provider = self.llm.provider
        return {
            "qdrant": qdrant, "index": index, "indexed_chunks": count,
            "embedding": "loaded" if self.embedder.loaded else "not_verified",
            "llm_provider": provider,
            "llm": ("mock" if provider == "mock" else
                    "configured_not_checked" if self.settings.gemini_configured else "not_configured"),
        }

    def _retrieve(self, request: SearchRequest, trace: Trace) -> Retrieval:
        start = perf_counter()
        try:
            from app.rag.retrieval import Keywords, reciprocal_rank_fusion, rerank

            query, finding = input_screen(request.query)
            if finding.decision != Decision.ALLOW:
                trace.security_findings.append(finding)
            if finding.decision == Decision.BLOCK:
                return Retrieval(request_id=trace.request_id, mode=request.retrieval_mode, chunks=[],
                                 reranking="no_candidates", latency_ms=elapsed(start),
                                 security_findings=trace.security_findings)
            query = policy_text(query)
            filters = {key: value for key in ("category", "document_id")
                       if (value := getattr(request, key)) is not None}
            mode, settings = request.retrieval_mode, self.settings
            with self._lock:
                chunks = self.store.snapshot()
                dense = self.store.search(self.embedder.query(query), settings.dense_top_k, filters
                                          ) if chunks and mode != "keyword" else []
                sparse = []
                if chunks and mode != "semantic":
                    if self._snapshot != chunks:
                        self._keywords, self._snapshot = Keywords(chunks), chunks
                    sparse = self._keywords.search(query, settings.bm25_top_k, filters)
                hits = []
                for hit in reciprocal_rank_fusion(dense, sparse, settings.rrf_k):
                    chunk, finding = screen_evidence(hit.chunk)
                    if finding.decision != Decision.ALLOW:
                        trace.security_findings.append(finding)
                    if chunk is not None:
                        hits.append(hit.model_copy(update={"chunk": chunk}))
                hits = hits[:settings.fused_top_k]
                requested = request.enable_reranking if request.enable_reranking is not None else settings.enable_reranking
                reranking = "disabled"
                if requested and not hits:
                    reranking = "no_candidates"
                elif requested:
                    try:
                        scores = self.reranker.scores(
                            query, [f"{hit.chunk.title}\n\n{hit.chunk.content}" for hit in hits])
                        hits = rerank(hits, scores)
                        reranking = "applied"
                    except Exception as exc:
                        logger.warning("rag_reranker_unavailable error_type=%s", type(exc).__name__)
                        reranking = "unavailable"
                trace.retrieved = [self._hit_trace(hit) for hit in hits]
                trace.reranking = reranking
            return Retrieval(request_id=trace.request_id, mode=mode,
                             chunks=hits[:request.top_k or settings.rerank_top_k],
                             reranking=reranking, latency_ms=elapsed(start), security_findings=trace.security_findings)
        except RagError as exc:
            trace.error = exc.code
            raise
        except Exception as exc:
            trace.error = "retrieval_unavailable"
            raise RagError(trace.error, "Retrieval failed. Check the index and provider configuration.") from exc
        finally:
            trace.retrieval_ms = elapsed(start)

    @staticmethod
    def _hit_trace(hit: Hit) -> dict:
        return {
            "chunk_id": hit.chunk.chunk_id, "document_id": hit.chunk.document_id,
            "semantic_rank": hit.semantic_rank, "bm25_rank": hit.bm25_rank,
            "fusion_score": hit.fusion_score, "rerank_score": hit.rerank_score,
        }

    def search(self, request: SearchRequest) -> Retrieval:
        trace = Trace(str(uuid4()), request.retrieval_mode)
        try:
            result = self._retrieve(request, trace)
            trace.selected_evidence = [hit.chunk.chunk_id for hit in result.chunks]
            return result
        finally:
            self.trace_sink(trace)

    def ask(self, request: SearchRequest) -> AskResponse:
        start = perf_counter()
        trace = Trace(str(uuid4()), request.retrieval_mode)
        try:
            retrieval = self._retrieve(request, trace)
            context = build_context(request.query, retrieval.chunks,
                                    self.settings.max_context_tokens, self.settings.output_tokens)
            trace.selected_evidence = [chunk.chunk_id for chunk in context.evidence]
            citations: list[Citation] = []
            provider = "not_called"
            if not context.evidence:
                answer = abstain("No relevant evidence fit the configured context budget." if retrieval.chunks
                                 else "No relevant support documents were retrieved.")
            else:
                generation_start = perf_counter()
                try:
                    result = self.llm.grounded(context.messages)
                finally:
                    trace.generation_ms = elapsed(generation_start)
                provider = self.llm.provider
                trace.token_usage = result.usage
                answer = result.value
                clean, finding = policy_output(answer.answer)
                if finding.decision != Decision.ESCALATE:
                    try:
                        citations = validate_citations(answer, context.evidence)
                    except ValueError:
                        finding = Finding(decision=Decision.ESCALATE, severity=Severity.HIGH,
                                          reason_codes=["invalid_citation"])
                if finding.decision != Decision.ALLOW:
                    trace.security_findings.append(finding)
                if finding.decision == Decision.ESCALATE:
                    trace.error = "grounding_validation_failed"
                    answer = abstain("The generated answer could not be verified against the supplied sources.")
                else:
                    reason = "Human support is recommended." if answer.requires_escalation else None
                    answer = answer.model_copy(update={"answer": clean, "escalation_reason": reason})
            retrieval = retrieval.model_copy(update={"security_findings": trace.security_findings})
            return AskResponse(answer=answer.answer, citations=citations, evidence_status=answer.evidence_status,
                               requires_escalation=answer.requires_escalation,
                               escalation_reason=answer.escalation_reason, retrieval_mode=retrieval.mode,
                               retrieval=retrieval, generation_latency_ms=trace.generation_ms,
                               context_token_estimate=context.token_estimate, token_usage=trace.token_usage,
                               generation_provider=provider, latency_ms=elapsed(start))
        except RagError as exc:
            trace.error = exc.code
            raise
        except Exception as exc:
            trace.error = "generation_failed"
            raise RagError(trace.error, "The support answer could not be generated.", 502) from exc
        finally:
            self.trace_sink(trace)


def abstain(reason: str) -> ModelAnswer:
    return ModelAnswer(answer="I don't have enough verified policy information to answer. "
                              "Please contact human support for help.", citations=[],
                       evidence_status="insufficient", requires_escalation=True, escalation_reason=reason)


def validate_citations(answer: ModelAnswer, evidence: list[Chunk]) -> list[Citation]:
    allowed = {(chunk.document_id, chunk.chunk_id): chunk for chunk in evidence}
    output = []
    seen = set()
    for item in answer.citations:
        key = (item.document_id, item.chunk_id)
        if key not in allowed:
            raise ValueError("Citation is not in the supplied evidence")
        if key not in seen:
            chunk = allowed[key]
            output.append(Citation(**item.model_dump(), title=chunk.title, source=chunk.source))
            seen.add(key)
    if answer.evidence_status == "supported" and not output:
        raise ValueError("A supported answer needs a citation")
    return output
