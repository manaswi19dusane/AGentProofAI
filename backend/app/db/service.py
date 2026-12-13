import secrets
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from uuid import UUID, uuid4

from sqlalchemy import select, true

from app.agents.models import AgentError
from app.security.pii_detector import mask
from app.config import environment
from app.db.models import (
    Approval, ApprovalStatus, AuditEvent, Conversation, Order, OrderStatus, PaymentStatus, Priority, Refund,
    RefundStatus, Role, Ticket, TicketStatus,
)
from app.db.repository import Repository
from app.security.approvals import action_hash, refund_action
from app.security.authorization import require_role
from app.security.schemas import Decision, Finding, Severity

REFUND_WINDOW = timedelta(days=30)
TICKET_TRANSITIONS = {
    TicketStatus.OPEN: {TicketStatus.ESCALATED, TicketStatus.RESOLVED},
    TicketStatus.ESCALATED: {TicketStatus.OPEN, TicketStatus.RESOLVED},
    TicketStatus.RESOLVED: set(),
}


def now_utc():
    return datetime.now(timezone.utc)


def as_utc(value):
    # SQLite drops offset metadata in compatible unit tests.
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def unavailable():
    return AgentError("record_unavailable", "The requested record is not available to this account.", 404)


class SupportService:
    def __init__(self, repo: Repository):
        self.repo = repo
        self.db = repo.session

    async def customer(self, user, *, lock=False):
        require_role(user, Role.CUSTOMER)
        row = await self.repo.customer_for(user.id, lock=lock)
        if row is None:
            raise AgentError("customer_unavailable", "The account has no customer record.", 403)
        return row

    async def orders(self, user, skip: int, limit: int):
        customer = await self.customer(user)
        return await self.repo.page(Order, Order.customer_id == customer.id, skip, limit)

    async def order(self, user, order_id: str, *, lock=False):
        customer = await self.customer(user)
        order = await self.repo.order_for(customer.id, order_id, lock=lock)
        if order is None:
            raise unavailable()
        return order

    async def refund(self, user, refund_id: str):
        customer = await self.customer(user)
        refund = await self.repo.refund_for(customer.id, refund_id)
        if refund is None:
            raise unavailable()
        return refund

    @staticmethod
    def eligibility_reason(order, existing=None):
        if order.payment_status != PaymentStatus.CAPTURED:
            return "no_captured_payment"
        if existing:
            return "existing_refund"
        if order.status == OrderStatus.CANCELLED:
            anchor = order.cancelled_at
        elif order.status == OrderStatus.DELIVERED and order.accepted_return:
            anchor = order.delivered_at
        else:
            return "return_not_accepted"
        now = now_utc()
        if anchor is None or not now - REFUND_WINDOW <= as_utc(anchor) <= now:
            return "outside_refund_window"
        return "eligible_demo_order"

    async def eligibility(self, user, order_id: str):
        order = await self.order(user, order_id)
        return self.eligibility_reason(order, await self.repo.refund_for_order(order.id))

    async def request_refund(self, user, order_id: str, *, approval_id: UUID | None = None,
                             conversation_id: UUID | None = None, expires_at=None, trace_id=None):
        order = await self.order(user, order_id, lock=True)
        if conversation_id is not None:
            await self.conversation(user, conversation_id)
        reason = self.eligibility_reason(order, await self.repo.refund_for_order(order.id))
        if reason != "eligible_demo_order":
            raise AgentError(reason, "This order is ineligible for a new simulated refund.", 409)
        if expires_at is None:
            try:
                minutes = int(environment().get("APPROVAL_EXPIRY_MINUTES") or 1440)
                if not 1 <= minutes <= 1440:
                    raise ValueError
            except ValueError as exc:
                raise AgentError("approval_config_invalid", "Approval configuration is unavailable.", 503) from exc
            expires_at = now_utc() + timedelta(minutes=minutes)
        refund = Refund(id=f"REF{order.id.removeprefix('ORD')}", order_id=order.id,
                        amount=order.amount, currency=order.currency, status=RefundStatus.PENDING)
        self.db.add(refund)
        await self.db.flush()
        approval = Approval(id=approval_id or uuid4(), refund_id=refund.id, conversation_id=conversation_id,
                            requested_by=user.id, expires_at=expires_at,
                            status=ApprovalStatus.PENDING)
        approval.action_payload = refund_action(approval, refund, order.customer_id)
        approval.action_hash = action_hash(approval.action_payload)
        self.db.add(approval)
        self.repo.audit("refund_requested", "pending", user.id, trace_id=trace_id, finding=Finding(
            decision=Decision.ESCALATE, reason_codes=["review_required"], metadata={"approval_id": str(approval.id)},
        ))
        await self.db.flush()
        return refund, approval

    def _expire_approval(self, approval, refund, *, actor_id=None, trace_id=None):
        if approval.status == ApprovalStatus.PENDING and as_utc(approval.expires_at) <= now_utc():
            approval.status = ApprovalStatus.EXPIRED
            if refund.status == RefundStatus.PENDING:
                refund.status = RefundStatus.EXPIRED
            self.repo.audit("approval_expired", "expired", actor_id, trace_id=trace_id, finding=Finding(
                decision=Decision.BLOCK, severity=Severity.MEDIUM, reason_codes=["approval_expired"],
                metadata={"approval_id": str(approval.id)},
            ))

    async def review_queue(self, reviewer, skip: int, limit: int, *, source: str | None = None):
        require_role(reviewer, Role.REVIEWER)
        pending = Approval.status == ApprovalStatus.PENDING
        overdue = select(Approval).where(pending, Approval.expires_at <= now_utc()).order_by(
            Approval.expires_at, Approval.id).limit(100).with_for_update(skip_locked=True)
        for approval in await self.db.scalars(overdue):
            self._expire_approval(approval, await self.db.get(Refund, approval.refund_id), actor_id=reviewer.id)
        criteria = pending & (Approval.expires_at > now_utc())
        if source is not None:
            criteria &= Approval.conversation_id.is_not(None) if source == "agent" else Approval.conversation_id.is_(None)
        return await self.repo.page(Approval, criteria, skip, limit)

    async def approval_state(self, user, approval_id: UUID, conversation_id: UUID):
        customer = await self.customer(user)
        approval = await self.repo.approval_for_review(approval_id, conversation_id)
        if approval is None or approval.requested_by != user.id:
            raise unavailable()
        refund = await self.repo.refund_for(customer.id, approval.refund_id)
        if refund is None:
            raise unavailable()
        self._expire_approval(approval, refund)
        return approval.status

    async def review_refund(self, reviewer, approval_id: UUID, decision: str, *,
                            owner=None, conversation_id: UUID | None = None, expected_order_id=None, expected_expiry=None,
                            trace_id=None):
        require_role(reviewer, Role.REVIEWER)
        if (environment().get("AGENT_ENABLE_HUMAN_APPROVAL") or "true").casefold() not in {"true", "1", "yes", "on"}:
            raise AgentError("approval_disabled", "Review is unavailable.", 503)
        if decision not in {"approve", "reject"}:
            raise AgentError("invalid_decision", "Check the review decision.", 422)
        approval = await self.repo.approval_for_review(approval_id, conversation_id)
        if approval is None or (owner is not None and approval.requested_by != owner.id):
            raise unavailable()
        if reviewer.id == approval.requested_by:
            raise AgentError("self_approval_denied", "A requester cannot review their own action.", 403)
        if approval.status != ApprovalStatus.PENDING:
            code = "approval_expired" if approval.status == ApprovalStatus.EXPIRED else "approval_consumed"
            raise AgentError(code, "The approval has been used or expired.", 409)

        refund = await self.db.get(Refund, approval.refund_id)
        self._expire_approval(approval, refund, actor_id=reviewer.id, trace_id=trace_id)
        if approval.status == ApprovalStatus.EXPIRED:
            # The caller reports 409 after this transaction commits the expiry.
            return refund

        requester = owner if owner is not None else await self.repo.user(approval.requested_by)
        customer = await self.customer(requester)
        if conversation_id is not None:
            await self.conversation(requester, conversation_id)
        order = await self.repo.order_for(customer.id, refund.order_id, lock=True)
        if order is None or refund.status != RefundStatus.PENDING:
            raise AgentError("approval_unavailable", "The approval is unavailable.", 409)
        expected = refund_action(approval, refund, order.customer_id)
        if (approval.action_payload != expected
                or not secrets.compare_digest(approval.action_hash.encode(), action_hash(expected).encode())
                or (expected_order_id is not None and expected_order_id != order.id)
                or (expected_expiry is not None and as_utc(approval.expires_at) != expected_expiry)
                or refund.amount != order.amount or refund.currency != order.currency):
            raise AgentError("approval_payload_mismatch", "The approved action no longer matches its request.", 409)

        if decision == "approve" and self.eligibility_reason(order) != "eligible_demo_order":
            raise AgentError("refund_ineligible", "The order is no longer eligible for a simulated refund.", 409)
        if as_utc(approval.expires_at) <= now_utc():
            self._expire_approval(approval, refund, actor_id=reviewer.id, trace_id=trace_id)
            return refund

        approved = decision == "approve"
        approval.status = ApprovalStatus.APPROVED if approved else ApprovalStatus.REJECTED
        approval.reviewed_by = reviewer.id
        approval.reviewed_at = approval.consumed_at = now_utc()
        refund.status = RefundStatus.APPROVED_SIMULATED if approved else RefundStatus.REJECTED
        self.repo.audit("refund_reviewed", approval.status.value, reviewer.id, trace_id=trace_id, finding=Finding(
            decision=Decision.ALLOW, metadata={"approval_id": str(approval.id), "review": decision},
        ))
        return refund

    async def ticket_scope(self, user):
        require_role(user, Role.CUSTOMER, Role.SUPPORT_AGENT)
        if user.role == Role.SUPPORT_AGENT:
            return self.repo.ticket_scope(None, user.id)
        return self.repo.ticket_scope((await self.customer(user)).id, None)

    async def tickets(self, user, skip: int, limit: int):
        return await self.repo.page(Ticket, await self.ticket_scope(user), skip, limit)

    async def ticket(self, user, key: str | int):
        row = await self.repo.ticket(key, await self.ticket_scope(user))
        if row is None:
            raise unavailable()
        return row

    async def create_ticket(self, user, text: str, category: str, priority: Priority = Priority.NORMAL,
                            idempotency_key: str | None = None, handoff: dict | None = None):
        customer = await self.customer(user, lock=True)
        clean = mask(text)[0]
        digest = sha256(" ".join(clean.casefold().split()).encode()).hexdigest()
        namespace = "handoff" if handoff is not None else "key"
        key = digest if idempotency_key is None else sha256(f"{namespace}:{idempotency_key}".encode()).hexdigest()
        existing = await self.repo.ticket_for_key(customer.id, key)
        if existing is not None:
            if handoff is None and idempotency_key is not None and (existing.text != clean or existing.priority != priority):
                raise AgentError("idempotency_conflict", "The key was already used with different ticket data.", 409)
            return existing, True
        ticket = Ticket(text=clean, predicted_category=category, customer_id=customer.id,
                        priority=priority, idempotency_key=key, handoff=handoff,
                        status=TicketStatus.ESCALATED if handoff is not None else TicketStatus.OPEN)
        self.db.add(ticket)
        await self.db.flush()
        ticket.reference = f"TKT{ticket.id + 1000}"
        self.repo.audit("ticket_escalated" if handoff is not None else "ticket_created", "success", user.id)
        return ticket, False

    async def change_ticket(self, user, key: str, next_status: TicketStatus | None, assignee: int | None):
        if assignee is not None:
            require_role(user, Role.ADMIN)
            if next_status is not None:
                raise AgentError("invalid_ticket_update", "Submit assignment separately from status updates.", 422)
            target = await self.repo.user(assignee)
            require_role(target, Role.SUPPORT_AGENT)
            ticket = await self.repo.ticket(key, Ticket.customer_id.is_not(None), lock=True)
            if ticket is None:
                raise unavailable()
            ticket.assigned_to = assignee
            self.repo.audit("ticket_assigned", "success", user.id)
            return ticket
        require_role(user, Role.SUPPORT_AGENT)
        ticket = await self.repo.ticket(key, await self.ticket_scope(user), lock=True)
        if ticket is None:
            raise unavailable()
        if next_status != ticket.status:
            if next_status not in TICKET_TRANSITIONS[ticket.status]:
                raise AgentError("invalid_ticket_transition", "This ticket status transition is unavailable.", 409)
            ticket.status = next_status
            self.repo.audit("ticket_status_updated", next_status.value, user.id)
        return ticket

    async def conversations(self, user, skip: int, limit: int):
        customer = await self.customer(user)
        return await self.repo.page(Conversation, Conversation.customer_id == customer.id, skip, limit)

    async def conversation(self, user, conversation_id: UUID):
        customer = await self.customer(user)
        row = await self.repo.conversation_for(customer.id, conversation_id)
        if row is None:
            raise unavailable()
        return row

    async def conversation_messages(self, user, conversation_id: UUID, skip: int, limit: int):
        conversation = await self.conversation(user, conversation_id)
        return conversation, await self.repo.messages(conversation.id, skip, limit)

    async def audit_log(self, user, skip: int, limit: int):
        require_role(user, Role.ADMIN)
        return await self.repo.page(AuditEvent, true(), skip, limit)
