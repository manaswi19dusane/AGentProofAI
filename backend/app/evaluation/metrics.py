from math import log2

from app.rag.evaluation import VARIANTS, document_metrics
from app.rag.models import Retrieval, SearchRequest

STRATEGIES = {name: (mode, rerank) for name, mode, rerank in VARIANTS}
RETRIEVAL_METRICS = ("hit_rate_at_k", "precision_at_k", "recall_at_k", "reciprocal_rank_at_k", "ndcg_at_k")


def search_request(query: str, strategy: str, k: int) -> SearchRequest:
    mode, rerank = STRATEGIES[strategy]
    return SearchRequest(query=query, retrieval_mode=mode, enable_reranking=rerank, top_k=k)


def retrieval_scores(ranking: list[str], relevant: list[str], k: int) -> dict[str, float | None]:
    if not relevant:
        return dict.fromkeys(RETRIEVAL_METRICS)
    expected = set(relevant)
    unique = list(dict.fromkeys(ranking))[:k]
    dcg = sum(1 / log2(rank + 1) for rank, doc in enumerate(unique, 1) if doc in expected)
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(len(expected), k) + 1))
    return {**document_metrics(unique, expected, k), "ndcg_at_k": dcg / ideal}


def retrieval_observation(retrieval: Retrieval) -> list[dict]:
    return [{
        "document_id": hit.chunk.document_id,
        "chunk_id": hit.chunk.chunk_id,
        "semantic_rank": hit.semantic_rank,
        "bm25_rank": hit.bm25_rank,
        "fusion_score": hit.fusion_score,
        "rerank_score": hit.rerank_score,
    } for hit in retrieval.chunks]
