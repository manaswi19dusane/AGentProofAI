import os
from uuid import uuid4

import pytest

from app.rag.config import KNOWLEDGE, Settings
from app.rag.ingest import load_chunks
from app.rag.models import SearchRequest
from app.rag.service import RagService
from app.rag.store import VectorStore
from tests.test_rag import FixtureEmbedder


@pytest.mark.skipif(os.getenv("RUN_RAG_MODEL_TESTS") != "1", reason="requires local/downloaded model weights")
def test_real_models_local_qdrant(tmp_path):
    service = RagService(Settings(qdrant_local_path=tmp_path))
    try:
        assert service.ingest()["upserted"] == 15
        result = service.search(SearchRequest(query="How long does a password reset link last?",
                                              enable_reranking=True))
        assert result.reranking == "applied"
        assert result.chunks[0].chunk.document_id == "POL-ACCESS"
        assert result.chunks[0].rerank_score is not None
    finally:
        service.close()


@pytest.mark.skipif(os.getenv("RUN_RAG_GEMINI") != "1", reason="requires credentials and may incur API cost")
def test_real_gemini_cited_answer(tmp_path):
    settings = Settings.from_env()
    if not settings.gemini_configured:
        pytest.skip("Gemini API key and model must be configured")
    settings = settings.model_copy(update={"qdrant_url": None, "qdrant_local_path": tmp_path})
    service = RagService(settings, embedder=FixtureEmbedder())
    try:
        service.ingest()
        result = service.ask(SearchRequest(query="How long does a password reset link last?",
                                           retrieval_mode="keyword", document_id="POL-ACCESS",
                                           top_k=1, enable_reranking=False))
        assert "30" in result.answer
        assert result.citations[0].document_id == "POL-ACCESS"
    finally:
        service.close()


@pytest.mark.skipif(os.getenv("RUN_RAG_QDRANT") != "1", reason="requires a dedicated Qdrant development server")
def test_remote_qdrant_roundtrip():
    settings = Settings.from_env()
    if not settings.qdrant_url:
        pytest.skip("Set QDRANT_URL for the opt-in server check")
    settings = settings.model_copy(update={"qdrant_collection": f"agentproof_test_{uuid4().hex}",
                                           "embedding_model": FixtureEmbedder.name})
    store = VectorStore(settings)
    try:
        chunks = load_chunks(KNOWLEDGE, 800, 120)
        embedder = FixtureEmbedder()
        assert store.replace(chunks, embedder)["upserted"] == len(chunks)
        assert store.search(embedder.query("refund"), 1, {"category": "refunds"})[0].category == "refunds"
    finally:
        if store.client.collection_exists(store.collection):
            store.client.delete_collection(store.collection)
        store.close()
