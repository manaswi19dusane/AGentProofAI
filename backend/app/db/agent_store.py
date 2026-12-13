from asyncio import AbstractEventLoop, run_coroutine_threadsafe

from asyncpg import PostgresError
from sqlalchemy.exc import SQLAlchemyError

from app.agents.business import EligibilityView, HandoffView, OrderView, RefundView, TicketView
from app.agents.models import AgentError
from app.agents.security import Principal
from app.agents.trajectory import Event, Trajectory
from app.db.database import session_factory
from app.db.models import AgentTrace, Conversation, ConversationMessage, MessageRole, Priority, Role, TraceEvent
from app.db.repository import Repository
from app.db.service import SupportService
from app.security.authorization import require_role
from app.security.pii_detector import mask


class PersistentAgentStore:
    """Run short async transactions from the existing synchronous graph workers."""

    def __init__(self, loop: AbstractEventLoop):
        self.loop = loop
        self.sessions = session_factory()

    def _call(self, fn, *args):
        async def transaction():
            async with self.sessions.begin() as db:
                return await fn(SupportService(Repository(db)), *args)

        try:
            return run_coroutine_threadsafe(transaction(), self.loop).result()
        except (PostgresError, SQLAlchemyError, OSError, TimeoutError) as exc:
            raise AgentError("database_unavailable", "The database operation could not be completed.", 503) from exc

    async def _owner(self, service, principal):
        user = await service.repo.user(principal.user_id)
        if (await service.customer(user)).id != principal.customer_id:
            raise AgentError("agent_access_denied", "The customer binding is unavailable.", 403)
        return user

    def customer_principal(self, user_id):
        async def load(service):
            customer = await service.customer(await service.repo.user(user_id))
            return Principal(user_id, customer.id)

        return self._call(load)

    def authorize_principal(self, principal):
        self._call(self._owner, principal)

    def order(self, principal, order_id):
        async def load(service):
            row = await service.order(await self._owner(service, principal), order_id)
            return OrderView(order_id=row.id, status=row.status,
                             estimated_delivery=row.estimated_delivery.isoformat() if row.estimated_delivery else None)

        return self._call(load)

    @staticmethod
    def _refund_view(row, order_id):
        if row is None:
            return RefundView(order_id=order_id, status="none", reference=None)
        reference = f"SIM-{order_id}" if row.status == "approved_simulated" else row.id
        return RefundView(order_id=order_id, status=row.status, reference=reference)

    def refund(self, principal, order_id):
        async def load(service):
            order = await service.order(await self._owner(service, principal), order_id)
            return self._refund_view(await service.repo.refund_for_order(order.id), order.id)

        return self._call(load)

    def eligibility(self, principal, order_id):
        async def load(service):
            reason = await service.eligibility(await self._owner(service, principal), order_id)
            return EligibilityView(order_id=order_id, eligible=reason == "eligible_demo_order", reason=reason)

        return self._call(load)

    def request_approval(self, principal, pending, *, trace_id=None):
        async def save(service):
            await service.request_refund(await self._owner(service, principal), pending.order_id,
                                         approval_id=pending.approval_id, conversation_id=pending.conversation_id,
                                         expires_at=pending.expires_at, trace_id=trace_id)

        self._call(save)

    def resolve_approval(self, run, pending):
        async def resolve(service):
            owner = await self._owner(service, run.principal)
            reviewer = await service.repo.user(run.reviewer.user_id)
            refund = await service.review_refund(reviewer, pending.approval_id, run.decision, owner=owner,
                                                 conversation_id=run.conversation_id, expected_order_id=pending.order_id,
                                                 expected_expiry=pending.expires_at, trace_id=run.trace_id)
            return self._refund_view(refund, pending.order_id)

        result = self._call(resolve)
        if result.status == "expired":
            raise AgentError("approval_expired", "This approval expired.", 409)
        return result

    def approval_state(self, principal, pending):
        async def load(service):
            return await service.approval_state(await self._owner(service, principal), pending.approval_id,
                                                pending.conversation_id)

        return self._call(load)

    @staticmethod
    def _ticket_view(row, existing=False):
        return TicketView(ticket_id=row.reference, category=row.predicted_category, status=row.status,
                          priority=row.priority, existing=existing)

    def ticket(self, principal, ticket_id):
        async def load(service):
            return self._ticket_view(await service.ticket(await self._owner(service, principal), ticket_id))

        return self._call(load)

    def create_ticket(self, principal, summary, category, priority):
        async def save(service):
            row, existing = await service.create_ticket(await self._owner(service, principal), summary, category,
                                                        Priority(priority))
            return self._ticket_view(row, existing)

        return self._call(save)

    def handoff(self, principal, reason, evidence, actions, *, conversation_id):
        async def save(service):
            summary = ("The customer requested a human support agent." if reason == "requested_human"
                       else "The agent could not resolve the request with the verified results and evidence.")
            row, _ = await service.create_ticket(await self._owner(service, principal), summary, "human_handoff",
                                                 Priority.HIGH, idempotency_key=f"{conversation_id}:{reason}",
                                                 handoff={"reason": reason, "evidence": evidence, "actions": actions})
            return HandoffView(handoff_id=f"HAND{row.id:04}", summary=row.text, **row.handoff)

        return self._call(save)

    def create_conversation(self, principal, key):
        async def save(service):
            await self._owner(service, principal)
            service.db.add(Conversation(id=key, customer_id=principal.customer_id))

        self._call(save)

    def check_conversation(self, principal, key):
        async def check(service):
            user = await self._owner(service, principal)
            await service.conversation(user, key)

        self._call(check)

    def save_run(self, run, response, message, *, trace_enabled):
        async def save(service):
            owner = await service.repo.customer_for(run.principal.user_id)
            if owner is None or owner.id != run.principal.customer_id:
                raise AgentError("agent_access_denied", "The customer binding is unavailable.", 403)
            if message is not None:
                service.db.add(ConversationMessage(conversation_id=run.conversation_id, role=MessageRole.USER,
                                                   content=message))
            service.db.add(ConversationMessage(conversation_id=run.conversation_id, role=MessageRole.ASSISTANT,
                                               content=mask(response.answer)[0]))
            if trace_enabled:
                service.db.add(AgentTrace(id=run.trace_id, request_id=run.request_id,
                                          conversation_id=run.conversation_id))
                await service.db.flush()
                for index, event in enumerate(run.events):
                    service.db.add(TraceEvent(
                        id=event.event_id, trace_id=run.trace_id, sequence=index, parent_event_id=event.parent_event_id,
                        node_name=event.node_name, event_type=event.event_type, timestamp=event.timestamp,
                        duration_ms=event.duration_ms, status=event.status, sanitized_metadata={
                            **event.sanitized_metadata,
                            **({"security": event.security.model_dump(mode="json")} if event.security else {}),
                        },
                    ))
            actor = run.reviewer.user_id if run.reviewer else run.principal.user_id
            for event in run.events:
                if event.security is not None:
                    service.repo.audit(event.event_type, event.status, actor, finding=event.security,
                                       trace_id=run.trace_id if trace_enabled else None,
                                       correlation_id=run.request_id, timestamp=event.timestamp)
            service.repo.audit("agent_execution", response.execution_status, actor,
                               trace_id=run.trace_id if trace_enabled else None, correlation_id=run.request_id)

        self._call(save)

    def get(self, trace_id, user_id, reviewer=None):
        async def load(service):
            actor = await service.repo.user(user_id)
            if reviewer is not None:
                require_role(actor, Role.REVIEWER)
            else:
                require_role(actor, Role.CUSTOMER)
            trace = await service.repo.trace_for(trace_id, user_id, reviewer is not None and reviewer.user_id == user_id)
            if trace is None:
                raise AgentError("trace_not_found", "Trace not found.", 404)
            events = [Event(
                event_id=row.id, trace_id=trace.id, request_id=trace.request_id, conversation_id=trace.conversation_id,
                parent_event_id=row.parent_event_id, node_name=row.node_name, event_type=row.event_type,
                timestamp=row.timestamp, duration_ms=row.duration_ms, status=row.status,
                sanitized_metadata={key: value for key, value in row.sanitized_metadata.items()
                                    if key != "security"},
                security=row.sanitized_metadata.get("security"),
            ) for row in await service.repo.trace_events(trace.id)]
            return Trajectory(trace_id=trace.id, request_id=trace.request_id,
                              conversation_id=trace.conversation_id, events=events)

        return self._call(load)
