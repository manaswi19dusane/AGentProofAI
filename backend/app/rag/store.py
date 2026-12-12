import math

from qdrant_client import QdrantClient, models

from app.rag.config import Settings
from app.rag.models import Chunk, RagError
from app.rag.providers import Embedder

CORPUS = "agentproof-synthetic-support-v1"


class VectorStore:
    def __init__(self, settings: Settings, *, client: QdrantClient | None = None):
        self.collection = settings.qdrant_collection
        self.embedding_name = settings.embedding_model
        if client is not None:
            self.client = client
        elif settings.qdrant_url:
            key = settings.qdrant_api_key
            self.client = QdrantClient(url=settings.qdrant_url, api_key=key.get_secret_value() if key else None,
                                       timeout=10)
        else:
            try:
                self.client = QdrantClient(path=str(settings.qdrant_local_path), force_disable_check_same_thread=True)
            except RuntimeError as exc:
                raise RagError("local_index_unavailable",
                               "Could not open the local index. Check its path and stop any other index process.") from exc

    @staticmethod
    def incompatible(message: str) -> RagError:
        return RagError("index_incompatible", message + " Choose a new QDRANT_COLLECTION and re-ingest.", 409)

    def schema(self, dimension: int | None = None, *, create: bool = False) -> bool:
        if not self.client.collection_exists(self.collection):
            if not create:
                return False
            self.client.create_collection(self.collection, vectors_config=models.VectorParams(
                size=dimension, distance=models.Distance.COSINE))
        vectors = self.client.get_collection(self.collection).config.params.vectors
        if (not isinstance(vectors, models.VectorParams) or vectors.distance != models.Distance.COSINE
                or (dimension is not None and dimension != vectors.size)):
            raise self.incompatible("Collection must use an unnamed cosine vector of the configured dimension.")
        return True

    def snapshot(self) -> list[Chunk]:
        if not self.schema():
            return []
        chunks = []
        cursor = None
        while True:
            rows, cursor = self.client.scroll(self.collection, limit=128, offset=cursor, with_payload=True)
            for row in rows:
                payload = row.payload or {}
                if payload.get("corpus") != CORPUS or payload.get("embedding_model") != self.embedding_name:
                    raise self.incompatible("Collection contains another corpus or embedding model.")
                chunk = Chunk.model_validate(payload)
                if str(row.id) != chunk.chunk_id:
                    raise self.incompatible("Stored chunk ID does not match the vector point ID.")
                chunks.append(chunk)
            if cursor is None:
                break
        return sorted(chunks, key=lambda chunk: chunk.chunk_id)

    def replace(self, chunks: list[Chunk], embedder: Embedder) -> dict[str, int]:
        if not chunks:
            raise ValueError("Refusing to replace the index with an empty corpus.")
        current = {chunk.chunk_id: chunk for chunk in self.snapshot()}
        wanted = {chunk.chunk_id: chunk for chunk in chunks}
        dimension = embedder.dimension
        self.schema(dimension, create=True)
        changed = [chunk for chunk in chunks if current.get(chunk.chunk_id) != chunk]
        vectors = embedder.documents([f"{chunk.title}\n\n{chunk.content}" for chunk in changed]) if changed else []
        if len(vectors) != len(changed) or any(
            len(vector) != dimension or not all(math.isfinite(value) for value in vector)
            for vector in vectors
        ):
            raise RagError("embedding_unavailable", "The embedding provider returned invalid document vectors.")
        points = [models.PointStruct(id=chunk.chunk_id, vector=vector, payload={
            **chunk.model_dump(mode="json"), "corpus": CORPUS, "embedding_model": self.embedding_name,
        }) for chunk, vector in zip(changed, vectors)]
        if points:
            self.client.upsert(self.collection, points=points, wait=True)
        stale = sorted(current.keys() - wanted.keys())
        if stale:
            self.client.delete(self.collection, models.PointIdsList(points=stale), wait=True)
        return {"chunks": len(chunks), "upserted": len(points), "removed": len(stale),
                "unchanged": len(chunks) - len(points)}

    def search(self, vector: list[float], limit: int, filters: dict[str, str]) -> list[Chunk]:
        if not vector or not all(math.isfinite(value) for value in vector):
            raise RagError("embedding_unavailable", "The embedding provider returned an invalid query vector.")
        if not self.schema(len(vector)):
            return []
        query_filter = models.Filter(must=[models.FieldCondition(key=key, match=models.MatchValue(value=value))
                                           for key, value in {"corpus": CORPUS, **filters}.items()])
        points = self.client.query_points(self.collection, query=vector, limit=limit,
                                          with_payload=True, query_filter=query_filter).points
        return [Chunk.model_validate(point.payload) for point in points]

    def close(self) -> None:
        self.client.close()
