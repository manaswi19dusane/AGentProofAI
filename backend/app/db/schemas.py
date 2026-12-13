from datetime import date, datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.db.models import ApprovalStatus, MessageRole, OrderStatus, PaymentStatus, Priority, RefundStatus, TicketStatus
from app.schemas import TicketIn, TicketOut


class Record(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class OrderOut(Record):
    id: str
    status: OrderStatus
    payment_status: PaymentStatus
    amount: Decimal
    currency: str
    estimated_delivery: date | None
    delivered_at: datetime | None
    cancelled_at: datetime | None
    created_at: datetime


class RefundOut(Record):
    id: str
    order_id: str
    status: RefundStatus
    amount: Decimal
    currency: str
    created_at: datetime


class RefundRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^ORD[0-9]{3,6}$")


class RefundRequested(BaseModel):
    refund: RefundOut
    approval_id: UUID


class SupportTicketIn(TicketIn):
    model_config = ConfigDict(extra="forbid")
    priority: Priority = Priority.NORMAL


class SupportTicketOut(TicketOut):
    reference: str
    status: TicketStatus
    priority: Priority
    assigned_to: int | None
    handoff: dict | None


class TicketPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: TicketStatus | None = None
    assigned_to: int | None = Field(None, gt=0, lt=2**31)

    @model_validator(mode="after")
    def one_operation(self):
        if (self.status is None) == (self.assigned_to is None):
            raise ValueError("Provide either a status update or an assignee.")
        return self


class MessageOut(Record):
    role: MessageRole
    content: str
    created_at: datetime


class ConversationOut(Record):
    id: UUID
    created_at: datetime


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]


class ApprovalOut(Record):
    id: UUID
    refund_id: str
    conversation_id: UUID | None
    status: ApprovalStatus
    expires_at: datetime


class ReviewIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "reject"]


class AuditOut(Record):
    id: int
    actor_id: int | None
    action: str
    outcome: str
    created_at: datetime
