import logging

from asyncpg import PostgresError
from sqlalchemy.exc import SQLAlchemyError

from app.db.database import session_factory
from app.db.repository import Repository
from app.security.schemas import Decision, Finding, Severity

logger = logging.getLogger("agentproof.audit")
APPROVAL_ERRORS = {"approval_consumed", "approval_expired", "approval_payload_mismatch", "self_approval_denied",
                   "approval_not_found", "refund_ineligible"}


async def persist_findings(kind, findings, actor_id=None):
    important = [finding for finding in findings if finding.decision != Decision.ALLOW]
    if not important:
        return
    try:
        async with session_factory().begin() as db:
            repo = Repository(db)
            for finding in important:
                repo.audit(kind, finding.decision.value, actor_id, finding=finding)
    except (PostgresError, SQLAlchemyError, OSError, TimeoutError, ValueError):
        # Failure to append an audit record never changes an HTTP denial.
        logger.warning("security_audit_unavailable event_type=%s", kind)


async def audit_http_denial(request, status, route):
    code = getattr(request.state, "security_error", None)
    if code in APPROVAL_ERRORS:
        event = "approval_replay" if code == "approval_consumed" else "approval_denied"
        severity = Severity.HIGH
    elif status == 401:
        event, code, severity = "authentication_failed", "invalid_credentials", Severity.MEDIUM
    elif status in {403, 404} and route != "(unmatched)":
        event, code, severity = "access_denied", "access_denied", Severity.MEDIUM
    elif status == 422 and route.startswith("/api/v1/agent/"):
        event, code, severity = "request_rejected", "invalid_agent_request", Severity.LOW
    else:
        return
    await persist_findings(event, [Finding(
        decision=Decision.BLOCK, severity=severity, reason_codes=[code], metadata={"route": route, "status": status},
    )], getattr(request.state, "actor_id", None))
