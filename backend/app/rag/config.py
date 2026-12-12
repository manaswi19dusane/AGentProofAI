import os
from pathlib import Path
from typing import Self

from dotenv import dotenv_values
from pydantic import BaseModel, Field, SecretStr, model_validator

BACKEND = Path(__file__).resolve().parents[2]
KNOWLEDGE = Path(__file__).with_name("knowledge")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Settings(BaseModel):
    google_api_key: SecretStr | None = None
    gemini_model: str = ""
    gemini_temperature: float = Field(0, ge=0, le=2)
    gemini_timeout: float = Field(20, gt=0, le=120)
    gemini_retries: int = Field(2, ge=0, le=3)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_query_prefix: str | None = None
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    qdrant_url: str = ""
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = Field("agentproof_support_v1", pattern=r"^[a-zA-Z0-9_-]+$")
    qdrant_local_path: Path = BACKEND / ".rag-index"
    chunk_size: int = Field(800, ge=2, le=2000)
    chunk_overlap: int = Field(120, ge=0)
    dense_top_k: int = Field(10, ge=1, le=50)
    bm25_top_k: int = Field(10, ge=1, le=50)
    rrf_k: int = Field(60, ge=1)
    fused_top_k: int = Field(10, ge=1, le=50)
    rerank_top_k: int = Field(4, ge=1, le=20)
    enable_reranking: bool = False
    max_context_tokens: int = Field(6000, ge=512, le=32000)
    output_tokens: int = Field(768, ge=64, le=8192)

    @model_validator(mode="after")
    def validate_limits(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.output_tokens >= self.max_context_tokens:
            raise ValueError("OUTPUT_TOKENS must be smaller than MAX_CONTEXT_TOKENS")
        return self

    @property
    def query_prefix(self) -> str:
        if self.embedding_query_prefix is not None:
            return self.embedding_query_prefix
        return BGE_QUERY_PREFIX if self.embedding_model == "BAAI/bge-small-en-v1.5" else ""

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_model.strip() and self.google_api_key
                    and self.google_api_key.get_secret_value().strip())

    @classmethod
    def from_env(cls) -> Self:
        values = {**dotenv_values(BACKEND.parent / ".env"), **os.environ}
        inputs = {key: values[key.upper()] for key in cls.model_fields
                  if values.get(key.upper()) not in (None, "")}
        if "EMBEDDING_QUERY_PREFIX" in values:
            inputs["embedding_query_prefix"] = values["EMBEDDING_QUERY_PREFIX"]
        if "qdrant_local_path" in inputs:
            inputs["qdrant_local_path"] = BACKEND / inputs["qdrant_local_path"]
        return cls.model_validate(inputs)
