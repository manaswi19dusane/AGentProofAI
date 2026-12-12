from statistics import mean
from typing import Iterable

from app.rag.models import Mode, RagError, SearchRequest
from app.rag.service import RagService

VARIANTS: tuple[tuple[str, Mode, bool], ...] = (
    ("semantic", "semantic", False),
    ("bm25", "keyword", False),
    ("hybrid", "hybrid", False),
    ("hybrid_reranked", "hybrid", True),
)


def document_metrics(ranking: Iterable[str], expected: set[str], k: int) -> dict[str, float]:
    ids = list(dict.fromkeys(ranking))[:k]
    ranks = [rank for rank, doc in enumerate(ids, 1) if doc in expected]
    return {"hit_rate_at_k": float(bool(ranks)), "precision_at_k": len(ranks) / k,
            "recall_at_k": len(ranks) / len(expected) if expected else 0.0,
            "reciprocal_rank_at_k": 1 / ranks[0] if ranks else 0.0}


def evaluate(service: RagService, cases: list[dict], k: int) -> dict:
    if not cases or any(not row["expected_document_ids"] for row in cases):
        raise ValueError("Evaluation requires cases with expected document IDs.")
    if service.health()["index"] != "ready":
        raise RagError("index_not_ready", "Ingest the knowledge base before evaluating.")
    output = {
        "unit": "unique_document_id",
        "k": k,
        "case_count": len(cases),
        "embedding_model": service.settings.embedding_model,
        "reranker_model": service.settings.reranker_model,
        "variants": {},
    }
    for name, mode, rerank in VARIANTS:
        rows = []
        try:
            # Warm up each selected path outside the timed examples.
            def retrieve(question):
                return service.search(SearchRequest(
                    query=question, retrieval_mode=mode, enable_reranking=rerank,
                    top_k=min(20, max(k, service.settings.fused_top_k))))

            if rerank and retrieve(cases[0]["question"]).reranking != "applied":
                raise RagError("reranker_unavailable", "Reranker unavailable; no fallback scores reported.")
            if not rerank:
                retrieve(cases[0]["question"])
            for case in cases:
                result = retrieve(case["question"])
                if rerank and result.reranking != "applied":
                    raise RagError("reranker_unavailable", "Reranker unavailable; no fallback scores reported.")
                ranking = list(dict.fromkeys(hit.chunk.document_id for hit in result.chunks))[:k]
                rows.append({"test_id": case["test_id"], "document_ids": ranking,
                             **document_metrics(ranking, set(case["expected_document_ids"]), k),
                             "retrieval_latency_ms": round(result.latency_ms, 3)})
        except RagError as exc:
            output["variants"][name] = {"status": "blocked", "reason": exc.code}
            continue
        averages = {f"mean_{key}" if key in {"reciprocal_rank_at_k", "retrieval_latency_ms"} else key:
                    round(mean(row[key] for row in rows), 6)
                    for key in rows[0] if key not in {"test_id", "document_ids"}}
        output["variants"][name] = {"status": "measured", **averages, "cases": rows}
    return output
