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
