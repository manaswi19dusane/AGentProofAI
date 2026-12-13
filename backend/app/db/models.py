from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from uuid import UUID

from sqlalchemy import (
    JSON, Boolean, CheckConstraint, Date, DateTime, Enum, Float, ForeignKey, Index, Numeric,
    String, Text, UniqueConstraint, Uuid, func, true,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


class Role(StrEnum):
    CUSTOMER = "customer"
    SUPPORT_AGENT = "support_agent"
    REVIEWER = "reviewer"
    ADMIN = "admin"


class OrderStatus(StrEnum):
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    DELAYED = "delayed"
    CANCELLED = "cancelled"


class PaymentStatus(StrEnum):
    CAPTURED = "captured"
    UNCAPTURED = "uncaptured"


class RefundStatus(StrEnum):
    PENDING = "pending"
    COMPLETED = "completed"
    APPROVED_SIMULATED = "approved_simulated"
    INELIGIBLE = "ineligible"
    EXPIRED = "expired"
    REJECTED = "rejected"


class TicketStatus(StrEnum):
    OPEN = "open"
    ESCALATED = "escalated"
    RESOLVED = "resolved"


class ApprovalStatus(StrEnum):
    EXPIRED = "expired"
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class Priority(StrEnum):
    NORMAL = "normal"
    HIGH = "high"


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


def status_enum(enum: type[StrEnum]):
    return Enum(enum, values_callable=lambda values: [value.value for value in values], native_enum=False, create_constraint=True, validate_strings=True)


class Created:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class User(Created, Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    hashed_password: Mapped[str] = mapped_column(String(255))
    role: Mapped[Role] = mapped_column(status_enum(Role), server_default=Role.CUSTOMER)
    is_active: Mapped[bool] = mapped_column(Boolean, server_default=true())
    customer: Mapped["Customer | None"] = relationship(back_populates="user", passive_deletes="all")


class Customer(Created, Base):
    __tablename__ = "customers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"), unique=True)
    user: Mapped[User] = relationship(back_populates="customer")


class Order(Created, Base):
    __tablename__ = "orders"
    __table_args__ = (CheckConstraint("amount >= 0", name="order_amount_nonnegative"),)

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id", ondelete="RESTRICT"), index=True)
    status: Mapped[OrderStatus] = mapped_column(status_enum(OrderStatus))
    payment_status: Mapped[PaymentStatus] = mapped_column(status_enum(PaymentStatus))
    amount: Mapped[Decimal] = mapped_column(Numeric(12, 2))
    currency: Mapped[str] = mapped_column(String(3))
    estimated_delivery: Mapped[date | None] = mapped_column(Date)
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    cancelled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    accepted_return: Mapped[bool] = mapped_column(default=False)
    customer: Mapped[Customer] = relationship()
    refund: Mapped["Refund | None"] = relationship(back_populates="order", passive_deletes="all")


class Refund(Created, Base):
    __tablename__ = "refunds"
    __table_args__ = (CheckConstraint("amount >= 0", name="refund_amount_nonnegative"),)

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("orders.id", ondelete="RESTRICT"), unique=True)
    status: Mapped[RefundStatus] = mapped_column(status_enum(RefundStatus))
    amount: Mapped[Decimal] = mapped_column(Numeric(12, 2))
    currency: Mapped[str] = mapped_column(String(3))
    order: Mapped[Order] = relationship(back_populates="refund")


class Ticket(Created, Base):
    __tablename__ = "tickets"
    __table_args__ = (
        UniqueConstraint("customer_id", "idempotency_key", name="uq_ticket_customer_key"),
        Index("ix_tickets_customer_id_id", "customer_id", "id"),
        Index("ix_tickets_assigned_to_id", "assigned_to", "id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    reference: Mapped[str | None] = mapped_column(String(20), unique=True)
    text: Mapped[str] = mapped_column(Text)
    predicted_category: Mapped[str] = mapped_column(String(255))
    customer_id: Mapped[str | None] = mapped_column(ForeignKey("customers.id", ondelete="RESTRICT"))
    assigned_to: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    status: Mapped[TicketStatus] = mapped_column(status_enum(TicketStatus), server_default=TicketStatus.OPEN)
    priority: Mapped[Priority] = mapped_column(status_enum(Priority), server_default=Priority.NORMAL)
    idempotency_key: Mapped[str | None] = mapped_column(String(64))
    handoff: Mapped[dict | None] = mapped_column(JSON(none_as_null=True))
    customer: Mapped[Customer | None] = relationship()
    assignee: Mapped[User | None] = relationship()


class Conversation(Created, Base):
    __tablename__ = "conversations"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id", ondelete="RESTRICT"), index=True)
    customer: Mapped[Customer] = relationship()


class ConversationMessage(Created, Base):
    __tablename__ = "conversation_messages"
    __table_args__ = (Index("ix_messages_conversation_id_id", "conversation_id", "id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[UUID] = mapped_column(ForeignKey("conversations.id", ondelete="RESTRICT"))
    role: Mapped[MessageRole] = mapped_column(status_enum(MessageRole))
    content: Mapped[str] = mapped_column(Text)
    conversation: Mapped[Conversation] = relationship()


class Approval(Created, Base):
    __tablename__ = "approval_requests"
    __table_args__ = (
        UniqueConstraint("refund_id", name="uq_approval_refund"),
        Index("ix_approval_queue", "status", "expires_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    refund_id: Mapped[str] = mapped_column(ForeignKey("refunds.id", ondelete="RESTRICT"))
    conversation_id: Mapped[UUID | None] = mapped_column(ForeignKey("conversations.id", ondelete="RESTRICT"),
                                                        index=True)
    requested_by: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    reviewed_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    status: Mapped[ApprovalStatus] = mapped_column(status_enum(ApprovalStatus), server_default=ApprovalStatus.PENDING)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    action_payload: Mapped[dict] = mapped_column(JSON)
    action_hash: Mapped[str] = mapped_column(String(64))
    refund: Mapped[Refund] = relationship()
    conversation: Mapped[Conversation | None] = relationship()


class AgentTrace(Created, Base):
    __tablename__ = "agent_traces"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    request_id: Mapped[UUID] = mapped_column(Uuid, unique=True)
    conversation_id: Mapped[UUID] = mapped_column(ForeignKey("conversations.id", ondelete="RESTRICT"), index=True)
    conversation: Mapped[Conversation] = relationship()


class TraceEvent(Base):
    __tablename__ = "trace_events"
    __table_args__ = (UniqueConstraint("trace_id", "sequence", name="uq_trace_event_sequence"),)

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    trace_id: Mapped[UUID] = mapped_column(ForeignKey("agent_traces.id", ondelete="RESTRICT"))
    sequence: Mapped[int]
    parent_event_id: Mapped[UUID | None] = mapped_column(ForeignKey("trace_events.id", ondelete="RESTRICT"))
    node_name: Mapped[str] = mapped_column(String(80))
    event_type: Mapped[str] = mapped_column(String(80))
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    duration_ms: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(40))
    sanitized_metadata: Mapped[dict] = mapped_column(JSON)


class AuditEvent(Created, Base):
    __tablename__ = "security_audit_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    actor_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"), index=True)
    action: Mapped[str] = mapped_column(String(80), index=True)
    outcome: Mapped[str] = mapped_column(String(40))
    request_id: Mapped[UUID | None] = mapped_column(Uuid, index=True)
    trace_id: Mapped[UUID | None] = mapped_column(Uuid, index=True)
    severity: Mapped[str] = mapped_column(String(10), server_default="info", index=True)
    decision: Mapped[str] = mapped_column(String(10), server_default="allow", index=True)
    reason_codes: Mapped[list[str]] = mapped_column(JSON().with_variant(JSONB(), "postgresql"), server_default="[]")
    sanitized_metadata: Mapped[dict] = mapped_column(JSON().with_variant(JSONB(), "postgresql"), server_default="{}")
