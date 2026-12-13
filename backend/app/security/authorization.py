import secrets

from app.agents.models import AgentError
from app.config import environment
from app.db.models import Role


def require_role(user, *roles: Role):
    if user is None or not user.is_active or user.role not in roles:
        raise AgentError("access_denied", "This account cannot perform this operation.", 403)


def verify_review_proof(proof: str | None):
    expected = environment().get("AGENT_REVIEWER_SECRET") or ""
    if len(expected) < 32 or not secrets.compare_digest((proof or "").encode(), expected.encode()):
        raise AgentError("reviewer_required", "An authorized reviewer is required.", 403)
