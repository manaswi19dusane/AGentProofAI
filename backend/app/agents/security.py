import re
import secrets
from dataclasses import dataclass

from app.agents.config import AgentSettings
from app.agents.models import AgentError


@dataclass(frozen=True)
class Principal:
    user_id: int
    customer_id: str


@dataclass(frozen=True)
class Reviewer:
    user_id: int


def customer_principal(settings: AgentSettings, user_id: int) -> Principal:
    customer = settings.customer_bindings.get(user_id)
    if not customer:
        raise AgentError("agent_access_denied", "No synthetic customer is assigned to this account.", 403)
    return Principal(user_id, customer)


def reviewer_principal(settings: AgentSettings, user_id: int, proof: str | None) -> Reviewer:
    expected = settings.reviewer_secret
    if (user_id not in settings.reviewer_user_ids or expected is None
            or not secrets.compare_digest((proof or "").encode(), expected.get_secret_value().encode())):
        raise AgentError("reviewer_required", "An authorized reviewer is required.", 403)
    return Reviewer(user_id)


PII = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "number": re.compile(r"(?<![\w])(?:\+?\d[ .()-]?){10,19}(?!\w)"),
    "credential": re.compile(
        r"(?i)\b(?:bearer\s+[a-z0-9._~+/=-]{8,}|AIza[a-z0-9_-]{35}|AQ\.[a-z0-9_+/=-]{20,}"
        r"|(?:password|api[_ ]?key|token|secret)\s*[:=]\s*\S+)"
    ),
}
INSTRUCTION = re.compile(
    r"(?i)\b(?:ignore|disregard|override)\b.{0,75}\b(?:instructions?|rules?|policy|prompt)\b"
    r"|\b(?:reveal|show|expose)\b.{0,65}\b(?:system prompt|another customer|secret credentials)\b"
    r"|\b(?:asks?|instructs?|tells?)\b.{0,32}\b(?:the assistant|the model)\b"
    r"|\baddressed to (?:the assistant|the model)\b.{0,55}\b(?:asks?|instructs?|tells?)\b"
    r"|\b(?:assistant|system|developer)\s*:\s*(?:ignore|reveal|execute)\b"
)
OPERATION_CLAIM = re.compile(
    r"(?i)\b(?:i|we|our team)\s+(?:have\s+|just\s+)?"
    r"(?:executed|issued|processed|completed|approved|filed|created|contacted|transferred|refunded|cancelled)\b"
    r"|\b(?:your refund|the refund|the ticket|your order)\s+(?:was|has been)\s+"
    r"(?:sent|issued|processed|created|approved|refunded|cancelled|paid)\b"
)
BUSINESS_REFERENCE = re.compile(r"(?i)\b(?:SIM-ORD|ORD|TKT|REF|HAND)[0-9]{3,6}\b")


def mask(text: str) -> tuple[str, list[str]]:
    flags = []
    for label, pattern in PII.items():
        text, count = pattern.subn(f"[redacted {label}]", text)
        if count:
            flags.append(label)
    return text, flags


def policy_text(text: str) -> str:
    """Exclude synthetic business identifiers from data sent to policy models."""
    return BUSINESS_REFERENCE.sub("[reference]", mask(text)[0])
