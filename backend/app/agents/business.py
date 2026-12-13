from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
from typing import Literal

from app.agents.models import AgentError, StrictModel
from app.agents.security import Principal


class OrderView(StrictModel):
    order_id: str
    status: Literal["shipped", "delivered", "delayed", "cancelled"]
    estimated_delivery: str | None


class RefundView(StrictModel):
    order_id: str
    status: Literal["none", "pending", "completed", "approved_simulated", "rejected", "ineligible", "expired"]
    reference: str | None


class EligibilityView(StrictModel):
    order_id: str
    eligible: bool
    reason: Literal["eligible_demo_order", "existing_refund", "no_captured_payment",
                    "return_not_accepted", "outside_refund_window"]


class TicketView(StrictModel):
    ticket_id: str
    category: str
    status: Literal["open", "escalated", "resolved"]
    priority: Literal["normal", "high"]
    existing: bool = False


class HandoffView(StrictModel):
    handoff_id: str
    reason: str
    summary: str
    evidence: list[str]
    actions: list[str]


@dataclass(frozen=True)
class Order:
    customer_id: str
    view: OrderView
    captured: bool = True
    accepted_return: bool = False


class SyntheticRepository:
    """Per-process fixtures, with no commerce API, payment vendor or actual money."""

    def __init__(self):
        rows = (
            (101, 1, "shipped", "2026-12-16"), (102, 1, "cancelled", None),
            (103, 1, "delivered", None), (104, 2, "delivered", None),
            (105, 2, "delayed", None), (106, 1, "cancelled", None),
            (107, 2, "cancelled", None), (108, 3, "delivered", None),
            (109, 3, "cancelled", None), (110, 3, "delayed", None),
            (111, 4, "shipped", "2026-12-18"), (112, 4, "cancelled", None),
            (113, 4, "delivered", None), (114, 5, "shipped", "2026-12-19"),
            (115, 5, "cancelled", None),
        )
        self.orders = {
            f"ORD{number}": Order(f"CUS{customer:03}", OrderView(
                order_id=f"ORD{number}", status=status, estimated_delivery=eta),
                captured=number != 109, accepted_return=number in (103, 108))
            for number, customer, status, eta in rows
        }
        self.refunds = {
            f"ORD{number}": RefundView(order_id=f"ORD{number}", status=status, reference=f"REF{number}")
            for number, status in ((106, "pending"), (107, "completed"), (108, "pending"),
                                   (112, "pending"), (115, "completed"))
        }
        self.tickets = {
            f"TKT{100 + number}": (f"CUS{number:03}", TicketView(
                ticket_id=f"TKT{100 + number}", status="open", priority="normal", category="shipping_delivery"))
            for number in range(1, 6)
        }
        self.handoffs: dict[str, tuple[Principal, HandoffView]] = {}
        self._ticket_keys: dict[tuple[str, str], str] = {}
        self._lock = RLock()

    @staticmethod
    def unavailable() -> AgentError:
        # A wrong owner and a nonexistent ID have the same observable denial.
        return AgentError("record_unavailable", "The requested record is not available to this account.", 404)

    def authorize_principal(self, principal: Principal):
        if not any(order.customer_id == principal.customer_id for order in self.orders.values()):
            raise self.unavailable()

    def order(self, principal: Principal, order_id: str) -> OrderView:
        row = self.orders.get(order_id)
        if row is None or row.customer_id != principal.customer_id:
            raise self.unavailable()
        return row.view

    def refund(self, principal: Principal, order_id: str) -> RefundView:
        self.order(principal, order_id)
        with self._lock:
            return self.refunds.get(order_id, RefundView(order_id=order_id, status="none", reference=None))

    def eligibility(self, principal: Principal, order_id: str) -> EligibilityView:
        self.order(principal, order_id)
        row = self.orders[order_id]
        with self._lock:
            if order_id in self.refunds:
                reason = "existing_refund"
            elif not row.captured:
                reason = "no_captured_payment"
            elif row.view.status == "cancelled" or row.accepted_return:
                reason = "eligible_demo_order"
            else:
                reason = "return_not_accepted"
            return EligibilityView(order_id=order_id, eligible=reason == "eligible_demo_order", reason=reason)

    def request_approval(self, principal, pending, *, trace_id=None):
        # Fixtures defer the simulated write until the reviewer resumes.
        self.order(principal, pending.order_id)

    def resolve_approval(self, run, pending):
        if run.decision == "approve":
            return self.record_simulated_refund(run.principal, pending.order_id)
        return None

    def record_simulated_refund(self, principal: Principal, order_id: str) -> RefundView:
        with self._lock:
            existing = self.refund(principal, order_id)
            if existing.status == "approved_simulated":
                return existing
            if not self.eligibility(principal, order_id).eligible:
                raise AgentError("refund_ineligible", "This order is no longer eligible for the simulated action.", 409)
            row = RefundView(order_id=order_id, status="approved_simulated", reference=f"SIM-{order_id}")
            self.refunds[order_id] = row
            return row

    def ticket(self, principal: Principal, ticket_id: str) -> TicketView:
        with self._lock:
            row = self.tickets.get(ticket_id)
            if row is None or row[0] != principal.customer_id:
                raise self.unavailable()
            return row[1]

    def create_ticket(self, principal: Principal, summary: str, category: str, priority: str) -> TicketView:
        digest = sha256(" ".join(summary.casefold().split()).encode()).hexdigest()
        key = (principal.customer_id, digest)
        with self._lock:
            if key in self._ticket_keys:
                return self.ticket(principal, self._ticket_keys[key]).model_copy(update={"existing": True})
            ticket_id = f"TKT{1000 + len(self._ticket_keys)}"
            row = TicketView(ticket_id=ticket_id, category=category, status="open", priority=priority)
            self._ticket_keys[key] = ticket_id
            self.tickets[ticket_id] = (principal.customer_id, row)
            return row

    def handoff(self, principal: Principal, reason: str, evidence: list[str], actions: list[str],
                *, conversation_id) -> HandoffView:
        with self._lock:
            handoff_id = f"HAND{len(self.handoffs) + 1:04}"
            summary = ("The customer requested a human support agent." if reason == "requested_human"
                       else "The agent could not resolve the request with the verified results and evidence.")
            row = HandoffView(handoff_id=handoff_id, reason=reason, summary=summary,
                              evidence=evidence.copy(), actions=actions.copy())
            self.handoffs[handoff_id] = (principal, row)
            return row
