from sqlalchemy import select

from app.security.schemas import Decision, Finding, Severity, request_id
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    AgentTrace, Approval, AuditEvent, Conversation, ConversationMessage, Customer, Order, Refund,
    Ticket, TraceEvent, User,
)


class Repository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def user(self, user_id: int):
        return await self.session.get(User, user_id)

    async def user_by_email(self, email: str, *, lock: bool = False):
        query = select(User).where(User.email == email)
        if lock:
            query = query.with_for_update().execution_options(populate_existing=True)
        return await self.session.scalar(query)

    async def customer_for(self, user_id: int, *, lock: bool = False):
        query = select(Customer).where(Customer.user_id == user_id)
        return await self.session.scalar(query.with_for_update() if lock else query)

    async def order_for(self, customer_id: str, order_id: str, *, lock: bool = False):
        query = select(Order).where(Order.id == order_id, Order.customer_id == customer_id)
        return await self.session.scalar(query.with_for_update() if lock else query)

    async def refund_for_order(self, order_id: str, *, lock: bool = False):
        query = select(Refund).where(Refund.order_id == order_id)
        return await self.session.scalar(query.with_for_update() if lock else query)

    async def refund_for(self, customer_id: str, refund_id: str):
        return await self.session.scalar(select(Refund).join(Refund.order).where(
            Refund.id == refund_id, Order.customer_id == customer_id))

    @staticmethod
    def ticket_scope(customer_id: str | None, assignee: int | None):
        if assignee is not None:
            return (Ticket.assigned_to == assignee) & Ticket.customer_id.is_not(None)
        return Ticket.customer_id == customer_id

    async def ticket(self, key: str | int, scope, *, lock: bool = False):
        identity = Ticket.id == key if isinstance(key, int) else Ticket.reference == key
        query = select(Ticket).where(identity, scope)
        return await self.session.scalar(query.with_for_update() if lock else query)

    async def ticket_for_key(self, customer_id: str, key: str):
        return await self.session.scalar(select(Ticket).where(
            Ticket.customer_id == customer_id, Ticket.idempotency_key == key))

    async def conversation_for(self, customer_id: str, conversation_id):
        return await self.session.scalar(select(Conversation).where(
            Conversation.id == conversation_id, Conversation.customer_id == customer_id))

    async def approval_for_review(self, approval_id, conversation_id, *, any_conversation=False):
        query = select(Approval).where(Approval.id == approval_id)
        if not any_conversation:
            query = query.where(Approval.conversation_id == conversation_id)
        return await self.session.scalar(query.with_for_update().execution_options(populate_existing=True))

    async def trace_for(self, trace_id, owner_id: int, review: bool):
        query = select(AgentTrace).join(AgentTrace.conversation).join(Conversation.customer).where(
            AgentTrace.id == trace_id)
        if not review:
            query = query.where(Customer.user_id == owner_id)
        return await self.session.scalar(query)

    async def trace_events(self, trace_id):
        return list(await self.session.scalars(select(TraceEvent).where(
            TraceEvent.trace_id == trace_id).order_by(TraceEvent.sequence)))

    async def page(self, model, criteria, skip: int, limit: int):
        query = select(model).where(criteria).order_by(model.created_at, model.id).offset(skip).limit(limit)
        return list(await self.session.scalars(query))

    async def messages(self, conversation_id, skip: int, limit: int):
        return await self.page(ConversationMessage, ConversationMessage.conversation_id == conversation_id, skip, limit)

    def audit(self, action: str, outcome: str, actor_id: int | None = None, *,
              finding: Finding | None = None, trace_id=None, correlation_id=None, timestamp=None):
        if finding is None:
            blocked = outcome == "denied"
            finding = Finding(decision=Decision.BLOCK if blocked else Decision.ALLOW,
                              severity=Severity.MEDIUM if blocked else Severity.INFO)
        fields = {"created_at": timestamp} if timestamp is not None else {}
        self.session.add(AuditEvent(
            actor_id=actor_id, action=action, outcome=outcome, request_id=correlation_id or request_id.get(),
            trace_id=trace_id, severity=finding.severity, decision=finding.decision,
            reason_codes=finding.reason_codes, sanitized_metadata=finding.metadata, **fields,
        ))
