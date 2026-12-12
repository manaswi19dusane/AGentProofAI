from dataclasses import dataclass
from threading import Lock
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel

from app.rag.config import Settings
from app.rag.models import ModelAnswer, RagError

T = TypeVar("T")
M = TypeVar("M", bound=BaseModel)
Messages = list[tuple[str, str]]


class Embedder(Protocol):
    name: str
    loaded: bool
    @property
    def dimension(self) -> int: ...
    def documents(self, texts: list[str]) -> list[list[float]]: ...
    def query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def scores(self, query: str, texts: list[str]) -> list[float]: ...


class SentenceEmbedder:
    def __init__(self, model: str, query_prefix: str):
        self.name = model
        self.query_prefix = query_prefix
        self._model = None
        self._lock = Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _get(self):
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.name, trust_remote_code=False)
                except Exception as exc:
                    raise RagError("embedding_unavailable", "Could not load the configured embedding model.") from exc
            return self._model

    @property
    def dimension(self) -> int:
        size = self._get().get_embedding_dimension()
        if not isinstance(size, int) or size < 1:
            raise RagError("embedding_unavailable", "The embedding model did not report a valid dimension.")
        return size

    def _encode(self, texts: list[str]) -> list[list[float]]:
        try:
            return self._get().encode(texts, batch_size=32, normalize_embeddings=True,
                                      show_progress_bar=False).tolist()
        except RagError:
            raise
        except Exception as exc:
            raise RagError("embedding_unavailable", "Could not encode support text.") from exc

    def documents(self, texts: list[str]) -> list[list[float]]:
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Document embeddings require nonblank text.")
        return self._encode(texts) if texts else []

    def query(self, text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Query embeddings require nonblank text.")
        return self._encode([self.query_prefix + text.strip()])[0]


class CrossEncoderReranker:
    def __init__(self, model: str):
        self.name = model
        self._model = None

    def scores(self, query: str, texts: list[str]) -> list[float]:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.name, max_length=512, trust_remote_code=False)
        return self._model.predict([(query, text) for text in texts],
                                   show_progress_bar=False).tolist()


@dataclass(frozen=True)
class Generation(Generic[T]):
    value: T
    usage: dict[str, int] | None = None


class GroundedLLM(Protocol):
    provider: str
    def grounded(self, messages: Messages) -> Generation[ModelAnswer]: ...


def provider_error(exc: Exception) -> RagError:
    error: BaseException | None = exc
    while error is not None:
        code = getattr(error, "code", None)
        if code in (401, 403) or (code == 400 and (
            "api_key_invalid" in str(error).lower() or "api key not valid" in str(error).lower()
        )):
            return RagError("gemini_auth_failed", "Gemini rejected the configured credentials or access.")
        if code == 404:
            return RagError("gemini_model_unavailable", "The configured Gemini model is unavailable.")
        if code == 429:
            return RagError("gemini_rate_limit", "Gemini rate limit reached. Try again later.", 429)
        if code in (408, 504) or type(error).__name__ in {"TimeoutError", "ReadTimeout", "ConnectTimeout"}:
            return RagError("gemini_timeout", "Gemini did not respond in time.", 504)
        error = error.__cause__
    return RagError("gemini_unavailable", "Gemini could not complete the request.", 502)


class Gemini:
    provider = "gemini"

    def __init__(self, settings: Settings, *, client=None):
        self.settings = settings
        self.provider = "mock" if client is not None else "gemini"
        self._client = client
        self._lock = Lock()

    def _get(self):
        with self._lock:
            if self._client is None:
                if not self.settings.gemini_configured:
                    raise RagError("gemini_not_configured", "Set GOOGLE_API_KEY and GEMINI_MODEL to generate answers.")
                from langchain_google_genai import ChatGoogleGenerativeAI

                self._client = ChatGoogleGenerativeAI(
                    model=self.settings.gemini_model.strip(), api_key=self.settings.google_api_key,
                    vertexai=False, temperature=self.settings.gemini_temperature,
                    timeout=self.settings.gemini_timeout, max_retries=self.settings.gemini_retries + 1,
                    max_output_tokens=self.settings.output_tokens,
                )
            return self._client

    @staticmethod
    def _usage(message) -> dict[str, int] | None:
        values = getattr(message, "usage_metadata", None) or {}
        return {key: values[key] for key in ("input_tokens", "output_tokens", "total_tokens")
                if isinstance(values.get(key), int)} or None

    def _invoke(self, messages: Messages, schema: type[BaseModel] | None = None, *, timeout: float | None = None):
        try:
            from langsmith import tracing_context

            model = self._get()
            with tracing_context(enabled=False):
                if schema is not None:
                    model = model.with_structured_output(schema, method="json_schema", include_raw=True)
                return model.invoke(messages, **({"timeout": timeout} if timeout is not None else {}))
        except RagError:
            raise
        except Exception as exc:
            raise provider_error(exc) from exc

    def text(self, messages: Messages) -> Generation[str]:
        raw = self._invoke(messages)
        return Generation(raw.text, self._usage(raw))

    def structured(self, messages: Messages, schema: type[M], *, timeout: float | None = None) -> Generation[M]:
        result = self._invoke(messages, schema, timeout=timeout)
        if not isinstance(result, dict) or result.get("parsing_error") or result.get("parsed") is None:
            raise RagError("gemini_invalid_output", "Gemini did not return valid structured output.", 502)
        try:
            parsed = schema.model_validate(result["parsed"])
        except ValueError as exc:
            raise RagError("gemini_invalid_output", "Gemini did not return valid structured output.", 502) from exc
        return Generation(parsed, self._usage(result.get("raw")))

    def grounded(self, messages: Messages) -> Generation[ModelAnswer]:
        return self.structured(messages, ModelAnswer)
