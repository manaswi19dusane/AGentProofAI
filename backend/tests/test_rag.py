import json
import secrets
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from app.rag.config import KNOWLEDGE, Settings
from app.rag.context import SYSTEM, build_context
from app.rag.evaluation import document_metrics, evaluate
from app.rag.ingest import load_chunks
from app.rag.models import CitationRef, Hit, ModelAnswer, RagError, SearchRequest
from app.rag.providers import Gemini, provider_error
from app.rag.retrieval import Keywords, reciprocal_rank_fusion, rerank
from app.rag.service import RagService, validate_citations
from app.rag.store import VectorStore


class FixtureEmbedder:
    """Deterministic vectors for tests only, independent of model downloads."""

    name = "fixture-embedder"
    loaded = True
    dimension = 3

    def documents(self, texts):
        return [self.query(text) for text in texts]

    def query(self, text):
        text = text.lower()
        return [1.0 if word in text else 0.01 for word in ("password", "refund", "shipping")]


class MockChat:
    def __init__(self, *, fake_citation=False):
        self.fake_citation = fake_citation
        self.messages = []

    def with_structured_output(self, schema, *, method, include_raw):
        assert schema is ModelAnswer and method == "json_schema" and include_raw
        return self

    def invoke(self, messages):
        self.messages = messages
        evidence = json.loads(messages[1][1])["evidence"][0]
        citation = CitationRef(document_id=evidence["document_id"],
                               chunk_id="not-retrieved" if self.fake_citation else evidence["chunk_id"])
        answer = ModelAnswer(answer="Fixture answer; no external model was called.", citations=[citation],
                             evidence_status="supported", requires_escalation=False, escalation_reason=None)
        return {"parsed": answer, "parsing_error": None, "raw": AIMessage(
            content="", usage_metadata={"input_tokens": 12, "output_tokens": 8, "total_tokens": 20})}


@pytest.fixture
def settings():
    return Settings(embedding_model=FixtureEmbedder.name)


@pytest.fixture
def memory(settings):
    client = QdrantClient(":memory:")
    store = VectorStore(settings, client=client)
    try:
        yield store
    finally:
        store.close()


def test_load_front_matter_text_chunking_and_stable_ids(tmp_path):
    text = ("A customer can use the secure return portal. " * 26).strip()
    (tmp_path / "policy.md").write_text(
        f"---\ndocument_id: TEST-POLICY\ntitle: Demo Policy\ncategory: demo\nversion: 2\n"
        f"effective_date: 2026-01-02\n---\n\n{text}\n", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text(" \n\n", encoding="utf-8")
    (tmp_path / "duplicate.txt").write_text(text, encoding="utf-8")
    (tmp_path / "z.txt").write_text("Plain text with no front matter.", encoding="utf-8")
    # The first path in stable order wins an exact duplicate of the entire body.
    (tmp_path / "duplicate.txt").rename(tmp_path / "y-copy.txt")
    chunks = load_chunks(tmp_path, 110, 20)
    policy = [chunk for chunk in chunks if chunk.document_id == "TEST-POLICY"]
    assert len(policy) > 1 and all(len(chunk.content) <= 110 for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert {chunk.source for chunk in chunks} == {"policy.md", "z.txt"}
    assert all(chunk.title == "Demo Policy" and chunk.category == "demo" and chunk.version == "2"
               and chunk.effective_date.isoformat() == "2026-01-02" for chunk in policy)
    assert chunks == load_chunks(tmp_path, 110, 20)


def test_conflicting_document_ids(tmp_path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.md").write_text(f"---\ndocument_id: SAME\n---\n\nContent {name}", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting"):
        load_chunks(tmp_path, 800, 120)


def test_persistent_index_reopens_idempotently_and_refreshes(tmp_path, settings):
    settings = settings.model_copy(update={"qdrant_local_path": tmp_path / "index"})
    root = tmp_path / "docs"
    root.mkdir()
    a = root / "a.txt"
    a.write_text("Password fixture: reset from account page.", encoding="utf-8")
    b = root / "b.txt"
    b.write_text("Refund fixture: issued to original method.", encoding="utf-8")
    first = RagService(settings, embedder=FixtureEmbedder())
    assert first.ingest(root) == {"chunks": 2, "upserted": 2, "removed": 0, "unchanged": 0}
    first.close()
    second = RagService(settings, embedder=FixtureEmbedder())
    try:
        assert second.ingest(root) == {"chunks": 2, "upserted": 0, "removed": 0, "unchanged": 2}
        assert second.search(SearchRequest(query="refund", retrieval_mode="keyword")).chunks[0].chunk.source == "b.txt"
        b.write_text("Shipping fixture: dispatch on weekdays.", encoding="utf-8")
        assert second.ingest(root) == {"chunks": 2, "upserted": 1, "removed": 1, "unchanged": 1}
        assert not second.search(SearchRequest(query="refund", retrieval_mode="keyword")).chunks
        assert second.search(SearchRequest(query="shipping", retrieval_mode="keyword")).chunks[0].chunk.source == "b.txt"
        with pytest.raises(ValueError, match="empty"):
            second.ingest(tmp_path / "missing")
        assert second.health()["indexed_chunks"] == 2
    finally:
        second.close()


def test_ingest_quarantines_documents_before_embedding(tmp_path, settings, memory):
    embedded = []

    class RecordingEmbedder(FixtureEmbedder):
        def documents(self, texts):
            embedded.extend(texts)
            return super().documents(texts)

    safe = tmp_path / "shipping.txt"
    safe.write_text("Shipping usually takes two business days.", encoding="utf-8")
    fixture = Path(__file__).parent / "fixtures" / "rag" / "untrusted-evidence.md"
    (tmp_path / fixture.name).write_bytes(fixture.read_bytes())
    service = RagService(settings, embedder=RecordingEmbedder(), store=memory)

    assert service.ingest(tmp_path)["upserted"] == 1
    assert len(embedded) == 1 and safe.read_text(encoding="utf-8") in embedded[0]
    assert [chunk.source for chunk in memory.snapshot()] == [safe.name]

    safe.unlink()
    with pytest.raises(ValueError, match="empty corpus"):
        service.ingest(tmp_path)
    assert len(embedded) == 1
    assert [chunk.source for chunk in memory.snapshot()] == [safe.name]


def test_incompatible_collection_is_not_recreated(memory):
    memory.client.create_collection(memory.collection, vectors_config=models.VectorParams(
        size=4, distance=models.Distance.COSINE))
    with pytest.raises(RagError, match="new QDRANT_COLLECTION"):
        memory.replace(load_chunks(KNOWLEDGE, 800, 120), FixtureEmbedder())
    assert memory.client.get_collection(memory.collection).config.params.vectors.size == 4


def test_bm25_exact_terms_and_metadata_filters(memory, settings):
    chunks = load_chunks(KNOWLEDGE, 800, 120)
    assert len(chunks) == 15 and all(chunk.document_id.startswith("POL-") for chunk in chunks)
    phrase = "PAY-3DS-01"
    matches = Keywords(chunks).search(phrase, 2, {})
    assert matches[0].document_id == "POL-PAY"
    memory.replace(chunks, FixtureEmbedder())
    service = RagService(settings, embedder=FixtureEmbedder(), store=memory)
    for mode in ("keyword", "semantic", "hybrid"):
        result = service.search(SearchRequest(query=phrase, retrieval_mode=mode, category="payments",
                                              document_id="POL-PAY"))
        assert [hit.chunk.document_id for hit in result.chunks] == ["POL-PAY"]


def test_rrf_is_one_based_and_deduplicates():
    a, b = load_chunks(KNOWLEDGE, 800, 120)[:2]
    first, second = reciprocal_rank_fusion([a, b, a], [b], 60)
    assert first.chunk == b and first.semantic_rank == 2 and first.bm25_rank == 1
    assert first.fusion_score == pytest.approx(1 / 62 + 1 / 61)
    assert second.chunk == a and second.fusion_score == pytest.approx(1 / 61)
    ranked = rerank([first, second], [-1, 3])
    assert ranked[0].chunk == a and ranked[0].semantic_rank == 1 and ranked[0].rerank_score == 3


def test_context_budget_duplicate_and_untrusted_fixture():
    fixture = Path(__file__).parent / "fixtures" / "rag"
    untrusted = Hit(chunk=load_chunks(fixture, 800, 120)[0])
    safe = next(chunk for chunk in load_chunks(KNOWLEDGE, 800, 120) if chunk.document_id == "POL-ACCESS")
    hit = Hit(chunk=safe)
    context = build_context("What is the password reset window?", [untrusted, hit, hit], 2400, 400)
    assert context.evidence == [safe] and context.token_estimate <= 2000
    assert context.messages[0] == ("system", SYSTEM)
    assert "MARIGOLD" not in repr(context.messages)
    body = json.loads(context.messages[1][1])
    assert body["evidence"][0]["chunk_id"] == safe.chunk_id
    limited = build_context("What is the window?", [hit], 1200, 450)
    assert limited.evidence == [] and limited.token_estimate <= 750
    assert build_context("x" * 2000, [hit], 900, 150).messages == []


def test_structured_usage_citations_and_traces(memory, settings):
    traces = []
    client = MockChat()
    service = RagService(settings, embedder=FixtureEmbedder(), store=memory, llm=Gemini(settings, client=client),
                         trace_sink=traces.append)
    service.ingest()
    query = SearchRequest(query="How long does a password reset link last?", retrieval_mode="keyword",
                          document_id="POL-ACCESS", top_k=1)
    result = service.ask(query)
    assert result.generation_provider == "mock" and result.token_usage["total_tokens"] == 20
    assert result.citations[0].document_id == "POL-ACCESS"
    assert "30 minutes" in client.messages[1][1]
    assert traces[0].selected_evidence == [result.citations[0].chunk_id]
    assert traces[0].retrieved[0]["bm25_rank"] == 1
    assert "password reset link" not in repr(traces[0])

    service.llm = Gemini(settings, client=MockChat(fake_citation=True))
    unsafe = service.ask(query)
    assert unsafe.evidence_status == "insufficient" and unsafe.requires_escalation and not unsafe.citations
    assert traces[-1].error == "grounding_validation_failed"
    assert unsafe.retrieval.security_findings[-1].reason_codes == ["invalid_citation"]


def test_no_evidence_does_not_call_gemini(memory, settings):
    client = MockChat()
    service = RagService(settings, embedder=FixtureEmbedder(), store=memory, llm=Gemini(settings, client=client))
    result = service.ask(SearchRequest(query="refund", retrieval_mode="keyword"))
    assert result.evidence_status == "insufficient" and result.generation_provider == "not_called"
    assert not client.messages
    with pytest.raises(ValueError, match="needs a citation"):
        validate_citations(ModelAnswer(answer="Unsupported", citations=[], evidence_status="supported",
                                       requires_escalation=False, escalation_reason=None), [])


def test_bad_structured_output_and_provider_error_redaction(settings):
    class BadChat(MockChat):
        def invoke(self, messages):
            return {"parsed": {"answer": "missing required fields"}, "raw": None}

    with pytest.raises(RagError, match="valid structured"):
        Gemini(settings, client=BadChat()).grounded([])
    with pytest.raises(ValidationError):
        Settings(chunk_size=100, chunk_overlap=120)
    from google.genai.errors import ClientError

    for code, label in ((401, "gemini_auth_failed"), (404, "gemini_model_unavailable"), (429, "gemini_rate_limit")):
        error = provider_error(ClientError(code, {"message": "sensitive provider details"}))
        assert error.code == label and "sensitive" not in str(error)


def test_langchain_uses_native_schema_and_provider_usage_without_network(monkeypatch):
    from google.genai.types import GenerateContentResponse

    settings = Settings(google_api_key=secrets.token_urlsafe(24), gemini_model="unit-test-model",
                        gemini_timeout=9, gemini_retries=1)
    service = Gemini(settings)
    observed = {}

    def synthetic_provider_response(**request):
        observed.update(request)
        payload = ModelAnswer(answer="No policy evidence.", citations=[], evidence_status="insufficient",
                              requires_escalation=True, escalation_reason="missing reusable evidence")
        return GenerateContentResponse.model_validate({
            "candidates": [{"finish_reason": "STOP", "content": {"role": "model",
                            "parts": [{"text": payload.model_dump_json()}]}}],
            "usage_metadata": {"prompt_token_count": 30, "candidates_token_count": 10, "total_token_count": 40},
        })

    monkeypatch.setattr(service._get().client.models, "generate_content", synthetic_provider_response)
    result = service.grounded([("system", SYSTEM), ("human", '{"question":"test","evidence":[]}')])
    config = observed["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema or config.response_schema
    assert config.http_options.timeout == 9000 and config.http_options.retry_options.attempts == 2
    assert config.max_output_tokens == settings.output_tokens
    assert result.value.evidence_status == "insufficient" and result.usage["total_tokens"] == 40


def test_rerank_fallback_is_explicit(memory, settings):
    class Unavailable:
        def scores(self, query, texts):
            raise RuntimeError("unavailable")

    service = RagService(settings, embedder=FixtureEmbedder(), store=memory, reranker=Unavailable())
    service.ingest()
    body = SearchRequest(query="refund", enable_reranking=True)
    assert service.search(body).reranking == "unavailable"
    assert all(hit.rerank_score is None for hit in service.search(body).chunks)
    cases = [{"test_id": "case", "question": "refund", "expected_document_ids": ["POL-REFUND"]}]
    report = evaluate(service, cases, 4)
    assert report["variants"]["hybrid_reranked"]["status"] == "blocked"
    assert report["variants"]["hybrid"]["status"] == "measured"


def test_document_metrics_count_unique_ids():
    scores = document_metrics(["A", "A", "B", "C"], {"B", "D"}, 3)
    assert scores == {"hit_rate_at_k": 1, "precision_at_k": 1 / 3, "recall_at_k": 0.5,
                      "reciprocal_rank_at_k": 0.5}


def test_api_and_existing_classifier(monkeypatch, memory, settings, sqlite_database):
    monkeypatch.setenv("JWT_SECRET_KEY", secrets.token_urlsafe(32))
    from app.main import app
    from app.routes.rag import get_rag

    service = RagService(settings, embedder=FixtureEmbedder(), store=memory,
                         llm=Gemini(settings, client=MockChat()))
    service.ingest()
    monkeypatch.setitem(app.dependency_overrides, get_rag, lambda: service)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/openapi.json").json()["info"]["title"] == "AgentProofAI API"
        prefix = "/api/v1/rag"
        health = client.get(prefix + "/health")
        assert health.status_code == 200 and health.json()["indexed_chunks"] == 15
        assert "key" not in health.text
        assert client.post(prefix + "/ingest", json={"path": "invalid"}).status_code == 404
        assert client.post(prefix + "/search", json={"query": "  "}).status_code == 422
        body = {"query": "How do I reset my password?", "retrieval_mode": "keyword"}
        result = client.post(prefix + "/search", json=body)
        assert result.status_code == 200
        assert result.json()["chunks"][0]["chunk"]["document_id"] == "POL-ACCESS"
        assert client.post(prefix + "/ask", json=body).status_code == 401
        user = {"email": "phase2@example.test", "password": secrets.token_urlsafe(14)}
        assert client.post("/auth/register", json=user).status_code == 201
        login = client.post("/auth/login", json=user)
        assert login.status_code == 200
        client.headers["Authorization"] = "Bearer " + login.json()["access_token"]
        ask = client.post(prefix + "/ask", json=body)
        assert ask.status_code == 200 and ask.json()["generation_provider"] == "mock"
        service.llm = Gemini(settings)
        error = client.post(prefix + "/ask", json=body)
        assert error.status_code == 503 and error.json()["detail"]["code"] == "gemini_not_configured"
        ticket = client.post("/tickets", json={"text": "I cannot log in to my account after resetting my password."})
        assert ticket.status_code == 200 and ticket.json()["predicted_category"] == "account_access"
        assert client.get(f"/tickets/{ticket.json()['id']}").json() == ticket.json()
        assert client.get("/tickets").json() == [ticket.json()]
