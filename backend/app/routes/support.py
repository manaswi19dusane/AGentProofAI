from asyncio import timeout
from typing import Annotated
from uuid import UUID

from anyio import to_thread
from fastapi import APIRouter, Depends, Header, Path, Query, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import get_current_user
from app.db.database import get_db
from app.db.models import Role, User
from app.db.repository import Repository
from app.db.schemas import (
    ApprovalOut, AuditOut, ConversationDetail, ConversationOut, OrderOut, RefundOut, RefundRequest,
    RefundRequested, ReviewIn, SupportTicketIn, SupportTicketOut, TicketPatch,
)
from app.db.service import SupportService
from app.security.authorization import require_role, verify_review_proof
from app.agents.models import AgentError
from app.ml.predictor import predict_ticket
from app.schemas import TicketIn, TicketOut

router = APIRouter(prefix="/api/v1")
legacy = APIRouter(tags=["tickets"])
CurrentUser = Annotated[User, Depends(get_current_user)]
Db = Annotated[AsyncSession, Depends(get_db)]
Skip = Annotated[int, Query(ge=0, le=2**31 - 1)]
Limit = Annotated[int, Query(ge=1, le=100)]
LegacyLimit = Annotated[int, Query(ge=1, le=500)]
LegacyTicketId = Annotated[int, Path(gt=0, lt=2**31)]
OrderId = Annotated[str, Path(pattern=r"^ORD[0-9]{3,6}$")]
RefundId = Annotated[str, Path(pattern=r"^REF[0-9]{3,6}$")]
TicketId = Annotated[str, Path(pattern=r"^TKT[0-9]{3,12}$")]
IdempotencyKey = Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=128)]
ReviewerProof = Annotated[str | None, Header(alias="X-Agent-Reviewer", max_length=256)]


async def service_dependency(db: Db):
    async with db.begin():
        yield SupportService(Repository(db))


Service = Annotated[SupportService, Depends(service_dependency, scope="function")]


async def classify(text: str):
    from app import main

    try:
        category, _ = await to_thread.run_sync(predict_ticket, text, main.model, main.vectorizer)
    except Exception as exc:
        raise AgentError("prediction_failed", "The ticket could not be classified.", 500) from exc
    return category


@router.get("/health/database", tags=["system"])
async def database_health(db: Db):
    async with timeout(6):
        await db.execute(text("SELECT 1"))
    return {"status": "ok", "database": db.bind.dialect.name}


@router.get("/orders", response_model=list[OrderOut], tags=["orders"])
async def orders(user: CurrentUser, service: Service, skip: Skip = 0, limit: Limit = 50):
    return await service.orders(user, skip, limit)


@router.get("/orders/{order_id}", response_model=OrderOut, tags=["orders"])
async def order(order_id: OrderId, user: CurrentUser, service: Service):
    return await service.order(user, order_id)


@router.get("/refunds/{refund_id}", response_model=RefundOut, tags=["refunds"])
async def refund(refund_id: RefundId, user: CurrentUser, service: Service):
    return await service.refund(user, refund_id)


@router.post("/refunds/request", response_model=RefundRequested, status_code=202, tags=["refunds"])
async def request_refund(body: RefundRequest, user: CurrentUser, service: Service):
    refund, approval = await service.request_refund(user, body.order_id)
    return {"refund": refund, "approval_id": approval.id}


@router.post("/tickets", response_model=SupportTicketOut, status_code=201, tags=["tickets"])
async def create_ticket(body: SupportTicketIn, user: CurrentUser, service: Service, response: Response,
                        idempotency_key: IdempotencyKey = None):
    require_role(user, Role.CUSTOMER)
    row, existing = await service.create_ticket(user, body.text, await classify(body.text), body.priority,
                                                idempotency_key=idempotency_key)
    if existing:
        response.status_code = 200
    return row


@router.get("/tickets", response_model=list[SupportTicketOut], tags=["tickets"])
async def tickets(user: CurrentUser, service: Service, skip: Skip = 0, limit: Limit = 50):
    return await service.tickets(user, skip, limit)


@router.get("/tickets/{ticket_id}", response_model=SupportTicketOut, tags=["tickets"])
async def ticket(ticket_id: TicketId, user: CurrentUser, service: Service):
    return await service.ticket(user, ticket_id)


@router.patch("/tickets/{ticket_id}", response_model=SupportTicketOut, tags=["tickets"])
async def update_ticket(ticket_id: TicketId, body: TicketPatch, user: CurrentUser, service: Service):
    require_role(user, Role.ADMIN if body.assigned_to is not None else Role.SUPPORT_AGENT)
    return await service.change_ticket(user, ticket_id, body.status, body.assigned_to)


@router.get("/conversations", response_model=list[ConversationOut], tags=["conversations"])
async def conversations(user: CurrentUser, service: Service, skip: Skip = 0, limit: Limit = 50):
    return await service.conversations(user, skip, limit)


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail, tags=["conversations"])
async def conversation(conversation_id: UUID, user: CurrentUser, service: Service, skip: Skip = 0, limit: Limit = 50):
    row, messages = await service.conversation_messages(user, conversation_id, skip, limit)
    return {"id": row.id, "created_at": row.created_at, "messages": messages}


@router.get("/approvals", response_model=list[ApprovalOut], tags=["approvals"])
async def review_queue(user: CurrentUser, service: Service, proof: ReviewerProof = None,
                       skip: Skip = 0, limit: Limit = 50):
    require_role(user, Role.REVIEWER)
    verify_review_proof(proof)
    return await service.review_queue(user, skip, limit)


@router.post("/approvals/{approval_id}/decision", response_model=RefundOut, tags=["approvals"])
async def review(approval_id: UUID, body: ReviewIn, request: Request, user: CurrentUser, service: Service,
                 proof: ReviewerProof = None):
    require_role(user, Role.REVIEWER)
    verify_review_proof(proof)
    refund = await service.review_refund(user, approval_id, body.decision)
    if refund.status == "expired":
        request.state.security_error = "approval_expired"
        return JSONResponse({"detail": {"code": "approval_expired", "message": "This approval expired."}}, 409)
    return refund


@router.get("/admin/audit-events", response_model=list[AuditOut], tags=["admin"])
async def audit_events(user: CurrentUser, service: Service, skip: Skip = 0, limit: Limit = 50):
    return await service.audit_log(user, skip, limit)


@legacy.post("/tickets", response_model=TicketOut)
async def legacy_create(body: TicketIn, user: CurrentUser, service: Service):
    require_role(user, Role.CUSTOMER)
    row, _ = await service.create_ticket(user, body.text, await classify(body.text))
    return row


@legacy.get("/tickets", response_model=list[TicketOut])
async def legacy_list(user: CurrentUser, service: Service, skip: Skip = 0, limit: LegacyLimit = 100):
    return await service.tickets(user, skip, limit)


@legacy.get("/tickets/{ticket_id}", response_model=TicketOut)
async def legacy_ticket(ticket_id: LegacyTicketId, user: CurrentUser, service: Service):
    return await service.ticket(user, ticket_id)
