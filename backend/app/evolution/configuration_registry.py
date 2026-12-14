import hashlib
import json

from app.rag.config import Settings

RAG_PARAMETERS = {"chunk_size", "chunk_overlap", "dense_top_k", "bm25_top_k", "rrf_k",
                  "fused_top_k", "rerank_top_k", "max_context_tokens", "output_tokens"}


def digest(value) -> str:
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


def capture_rag_settings(settings: Settings) -> dict[str, int]:
    return settings.model_dump(include=RAG_PARAMETERS)


def configuration_baseline(run) -> tuple[str, dict]:
    baseline = {
        "application_version": run.application_version,
        "generation_model": run.model_name,
        "judge_model": run.judge_model,
        "judge_prompt_version": run.prompt_version,
        "embedding_model": run.embedding_model,
        "reranker_model": run.reranker_model,
        "run_options": run.options.model_dump(mode="json", exclude={"case_id", "category", "suite"}),
        "rag": run.rag_parameters,
    }
    return digest(baseline), baseline
