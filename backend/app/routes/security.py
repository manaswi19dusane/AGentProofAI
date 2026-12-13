from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from anyio import to_thread
from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import func, select, true

from app.agents.models import AgentError, ApprovalRequest
from app.agents.security import Reviewer
from app.db.models import Approval, ApprovalStatus, AuditEvent, ConversationMessage, MessageRole, Role
from app.db.repository import Repository
from app.db.schemas import ApprovalOut
from app.db.service import SupportService, unavailable
from app.security.authorization import require_role, verify_review_proof
from app.routes.agent import _local_client
from app.routes.support import CurrentUser, Db, Limit, ReviewerProof, Service, Skip
from app.security.schemas import Decision, Severity

router = APIRouter(prefix="/api/v1")


class SecurityEvent(BaseModel):
    event_id: int
    request_id: UUID | None
    trace_id: UUID | None
    actor_id: int | None
    event_type: str
    severity: Severity
    decision: Decision
    timestamp: datetime
    reason_codes: list[str]
    metadata: dict


class SecuritySummary(BaseModel):
    total: int
    by_decision: dict[Decision, int]
    by_severity: dict[Severity, int]


class ReviewedApproval(BaseModel):
    approval_id: UUID
    status: ApprovalStatus
    workflow_resumed: bool


EventType = Annotated[str | None, Query(pattern=r"^[a-z][a-z0-9_]{0,79}$")]


def event_filter(event_type, severity, decision, trace_id, request_id):
    filters = (
        (AuditEvent.action, event_type), (AuditEvent.severity, severity), (AuditEvent.decision, decision),
        (AuditEvent.trace_id, trace_id), (AuditEvent.request_id, request_id),
    )
    criteria = true()
    for field, value in filters:
        if value is not None:
            criteria = criteria & (field == value)
    return criteria


@router.get("/security/events", response_model=list[SecurityEvent], tags=["security"])
async def security_events(
    user: CurrentUser, service: Service, skip: Skip = 0, limit: Limit = 50,
    event_type: EventType = None, severity: Severity | None = None, decision: Decision | None = None,
    trace_id: UUID | None = None, request_id: UUID | None = None,
):
    require_role(user, Role.ADMIN)
    criteria = event_filter(event_type, severity, decision, trace_id, request_id)
    rows = await service.repo.page(AuditEvent, criteria, skip, limit)
    return [SecurityEvent(event_id=row.id, request_id=row.request_id, trace_id=row.trace_id, actor_id=row.actor_id,
                          event_type=row.action, severity=row.severity, decision=row.decision, timestamp=row.created_at,
                          reason_codes=row.reason_codes, metadata=row.sanitized_metadata) for row in rows]


@router.get("/security/summary", response_model=SecuritySummary, tags=["security"])
async def security_summary(
    user: CurrentUser, service: Service, event_type: EventType = None, severity: Severity | None = None,
    decision: Decision | None = None, trace_id: UUID | None = None, request_id: UUID | None = None,
):
    require_role(user, Role.ADMIN)
    counts = await service.db.execute(
        select(AuditEvent.decision, AuditEvent.severity, func.count(AuditEvent.id))
        .where(event_filter(event_type, severity, decision, trace_id, request_id))
        .group_by(AuditEvent.decision, AuditEvent.severity)
    )
    decisions = dict.fromkeys(Decision, 0)
    severities = dict.fromkeys(Severity, 0)
    for outcome, level, count in counts:
        decisions[Decision(outcome)] += count
        severities[Severity(level)] += count
    return SecuritySummary(total=sum(decisions.values()), by_decision=decisions, by_severity=severities)


@router.get("/approvals/pending", response_model=list[ApprovalOut], tags=["approvals"])
async def pending_approvals(user: CurrentUser, service: Service, proof: ReviewerProof = None,
                            skip: Skip = 0, limit: Limit = 50, source: Literal["agent", "rest"] | None = None):
    require_role(user, Role.REVIEWER)
    verify_review_proof(proof)
    return await service.review_queue(user, skip, limit, source=source)


async def review_approval(approval_id, decision, request, user, db, proof):
    require_role(user, Role.REVIEWER)
    verify_review_proof(proof)
    async with db.begin():
        approval = await db.get(Approval, approval_id)
        if approval is None:
            raise unavailable()
        conversation_id = approval.conversation_id
    if conversation_id is not None and not _local_client(request):
        raise AgentError("agent_local_only", "Agent approval is available only via loopback.", 403)

    agent = getattr(request.app.state, "agent", None)
    if (conversation_id is not None and agent is not None
            and agent.has_pending_checkpoint(conversation_id, approval_id)):
        response = await to_thread.run_sync(agent.approve, ApprovalRequest(
            conversation_id=conversation_id, approval_id=approval_id, decision=decision,
        ), Reviewer(user.id))
        async with db.begin():
            current = await db.get(Approval, approval_id, populate_existing=True)
        return ReviewedApproval(approval_id=approval_id, status=current.status,
                                workflow_resumed=response.approval_status in {"approved", "rejected"})

    # A persisted approval may be reviewed even if the original worker is gone.
    # The durable receipt is a business result, and no graph execution is inferred.
    async with db.begin():
        service = SupportService(Repository(db))
        refund = await service.review_refund(user, approval_id, decision, conversation_id=conversation_id)
        if refund.status == "expired":
            request.state.security_error = "approval_expired"
            return JSONResponse({"detail": {"code": "approval_expired", "message": "This approval expired."}}, 409)
        status = ApprovalStatus.APPROVED if decision == "approve" else ApprovalStatus.REJECTED
        if conversation_id is not None:
            message = ("Reviewer approved a simulated refund. No money moved." if decision == "approve"
                       else "The reviewer rejected the simulated refund request.")
            db.add(ConversationMessage(conversation_id=conversation_id, role=MessageRole.ASSISTANT, content=message))
    return ReviewedApproval(approval_id=approval_id, status=status, workflow_resumed=False)


@router.post("/approvals/{approval_id}/approve", response_model=ReviewedApproval, tags=["approvals"])
async def approve(approval_id: UUID, request: Request, user: CurrentUser, db: Db, proof: ReviewerProof = None):
    return await review_approval(approval_id, "approve", request, user, db, proof)


@router.post("/approvals/{approval_id}/reject", response_model=ReviewedApproval, tags=["approvals"])
async def reject(approval_id: UUID, request: Request, user: CurrentUser, db: Db, proof: ReviewerProof = None):
    return await review_approval(approval_id, "reject", request, user, db, proof)
