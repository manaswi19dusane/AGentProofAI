from app.config import environment


def judge_model_name() -> str:
    return (environment().get("EVALUATION_JUDGE_MODEL") or "").strip()


def paid_api_enabled() -> bool:
    return (environment().get("EVALUATION_ENABLE_GEMINI") or "").casefold() in {"1", "true", "yes"}
