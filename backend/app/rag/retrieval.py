import math
import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.rag.models import Chunk, Hit

TERM = re.compile(r"[^\W_]+(?:[-_.][^\W_]+)*")


def tokenize(text: str) -> list[str]:
    tokens = []
    for term in TERM.findall(text.casefold()):
        tokens.append(term)
        pieces = re.split(r"[-_.]", term)
        if len(pieces) > 1:
            tokens.extend(pieces)
    return tokens


class Keywords:
    def __init__(self, chunks: list[Chunk]):
        entries = [(chunk, tokenize(f"{chunk.title} {chunk.content}")) for chunk in chunks]
        self.entries = [(chunk, tokens) for chunk, tokens in entries if tokens]
        self.terms = [set(tokens) for _, tokens in self.entries]
        self.index = BM25Okapi([tokens for _, tokens in self.entries]) if self.entries else None

    def search(self, query: str, limit: int, filters: dict[str, str]) -> list[Chunk]:
        query_tokens = list(dict.fromkeys(tokenize(query)))
        if not query_tokens or self.index is None:
            return []
        query_terms = set(query_tokens)
        scores = self.index.get_scores(query_tokens)
        matches = [(chunk, score) for (chunk, _), terms, score in zip(self.entries, self.terms, scores)
                   if query_terms & terms and all(getattr(chunk, key) == value for key, value in filters.items())]
        return [chunk for chunk, _ in sorted(matches, key=lambda item: (-item[1], item[0].chunk_id))[:limit]]


def reciprocal_rank_fusion(dense: list[Chunk], sparse: list[Chunk], k: int) -> list[Hit]:
    results: dict[str, Hit] = {}
    for candidates, rank_field in ((dense, "semantic_rank"), (sparse, "bm25_rank")):
        for rank, chunk in enumerate(candidates, start=1):
            hit = results.setdefault(chunk.chunk_id, Hit(chunk=chunk, fusion_score=0.0))
            if getattr(hit, rank_field) is None:
                setattr(hit, rank_field, rank)
                hit.fusion_score += 1 / (k + rank)
    return sorted(results.values(), key=lambda hit: (-hit.fusion_score, hit.chunk.chunk_id))


def rerank(hits: list[Hit], scores: list[float]) -> list[Hit]:
    if len(hits) != len(scores) or not all(math.isfinite(score) for score in scores):
        raise ValueError("Invalid reranker scores")
    ranked = [hit.model_copy(update={"rerank_score": score}) for hit, score in zip(hits, scores)]
    return sorted(ranked, key=lambda hit: -hit.rerank_score)
