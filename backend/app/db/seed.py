import asyncio
from datetime import timedelta
from decimal import Decimal
from uuid import NAMESPACE_URL, uuid5

from anyio import to_thread
from sqlalchemy import text

from app.agents.business import SyntheticRepository
from app.auth import get_password_hash
from app.config import environment
from app.db.database import make_engine, session_factory
from app.db.models import (
    Approval, ApprovalStatus, Customer, Order, OrderStatus, PaymentStatus, Priority, Refund, RefundStatus,
    Role, Ticket, TicketStatus, User,
)
from app.db.repository import Repository
from app.db.service import now_utc
from app.security.approvals import action_hash, refund_action


ACCOUNTS = {
    Role.CUSTOMER: tuple(f"customer{number}@example.test" for number in range(1, 6)),
    Role.SUPPORT_AGENT: ("support1@example.test", "support2@example.test"),
    Role.REVIEWER: ("reviewer@example.test",),
    Role.ADMIN: ("admin@example.test",),
}
PASSWORD_ENV = {
    Role.CUSTOMER: "SEED_CUSTOMER_PASSWORD",
    Role.SUPPORT_AGENT: "SEED_SUPPORT_PASSWORD",
    Role.REVIEWER: "SEED_REVIEWER_PASSWORD",
    Role.ADMIN: "SEED_ADMIN_PASSWORD",
}


async def seed(sessions, passwords):
    values = [passwords.get(role) or "" for role in ACCOUNTS]
    if any(not 12 <= len(value) <= 128 for value in values) or len(set(values)) != len(values):
        raise ValueError("Set a distinct 12–128 character password for each synthetic account role.")

    fixtures = SyntheticRepository()
    now = now_utc()
    # Hash outside the write transaction. Existing accounts retain their original hash.
    hashes = {role: await to_thread.run_sync(get_password_hash, passwords[role]) for role in ACCOUNTS}
    added = dict(users=0, customers=0, orders=0, refunds=0, tickets=0, approvals=0)
    async with sessions.begin() as db:
        if db.bind.dialect.name == "postgresql":
            await db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": 413701})
        repo = Repository(db)
        users = {}
        for role, emails in ACCOUNTS.items():
            for number, email in enumerate(emails, 1):
                user = await repo.user_by_email(email)
                if user is None:
                    user = User(email=email, hashed_password=hashes[role], role=role)
                    db.add(user)
                    await db.flush()
                    added["users"] += 1
                if user.role != role:
                    raise ValueError("A reserved seed account already exists with a different role.")
                if role == Role.CUSTOMER:
                    customer_id = f"CUS{number:03}"
                    customer = await repo.customer_for(user.id)
                    if customer is None:
                        db.add(Customer(id=customer_id, user_id=user.id))
                        await db.flush()
                        added["customers"] += 1
                    elif customer.id != customer_id:
                        raise ValueError("A reserved seed account already has a different customer record.")
                    users[customer_id] = user.id
                else:
                    users[email] = user.id

        for order_id, sample in fixtures.orders.items():
            existing = await db.get(Order, order_id)
            if existing is not None:
                if existing.customer_id != sample.customer_id:
                    raise ValueError("A seed order reference already belongs to another customer.")
                continue
            status = OrderStatus(sample.view.status)
            estimate = now.date() + timedelta(days=4) if sample.view.estimated_delivery else None
            age = timedelta(days=40 if order_id == "ORD112" else 5)
            db.add(Order(id=order_id, customer_id=sample.customer_id, status=status,
                         payment_status=PaymentStatus.CAPTURED if sample.captured else PaymentStatus.UNCAPTURED,
                         amount=Decimal("49.90") + int(order_id.removeprefix("ORD")), currency="USD",
                         estimated_delivery=estimate, delivered_at=now - age if status == OrderStatus.DELIVERED else None,
                         cancelled_at=now - age if status == OrderStatus.CANCELLED else None,
                         accepted_return=sample.accepted_return))
            added["orders"] += 1
        await db.flush()

        for order_id, status in (("ORD106", RefundStatus.PENDING), ("ORD107", RefundStatus.COMPLETED),
                                 ("ORD108", RefundStatus.PENDING), ("ORD109", RefundStatus.INELIGIBLE),
                                 ("ORD115", RefundStatus.COMPLETED)):
            if await repo.refund_for_order(order_id):
                continue
            order = await db.get(Order, order_id)
            refund = Refund(id=f"REF{order_id[3:]}", order_id=order_id, status=status,
                            amount=order.amount, currency=order.currency)
            db.add(refund)
            await db.flush()
            added["refunds"] += 1
            if status == RefundStatus.PENDING:
                approval = Approval(id=uuid5(NAMESPACE_URL, f"https://example.test/agentproof/approval/{order_id}"),
                                    refund_id=refund.id, requested_by=users[order.customer_id],
                                    status=ApprovalStatus.PENDING, expires_at=now + timedelta(days=1))
                approval.action_payload = refund_action(approval, refund, order.customer_id)
                approval.action_hash = action_hash(approval.action_payload)
                db.add(approval)
                added["approvals"] += 1

        for number in range(1, 11):
            reference = f"TKT{100 + number}"
            customer_id = f"CUS{1 + (number - 1) % 5:03}"
            existing = await repo.ticket(reference, Ticket.reference.is_not(None))
            if existing is not None:
                if existing.customer_id != customer_id:
                    raise ValueError("A seed ticket reference already belongs to another customer.")
                continue
            assignee = users[f"support{1 + (number - 1) % 2}@example.test"]
            db.add(Ticket(reference=reference, customer_id=customer_id, assigned_to=assignee,
                          text=f"Synthetic delivery follow-up {number}", predicted_category="shipping_delivery",
                          priority=Priority.NORMAL, status=TicketStatus.OPEN))
            added["tickets"] += 1
    return added


async def main():
    config = environment()
    engine = make_engine()
    try:
        added = await seed(session_factory(engine), {role: config.get(key) for role, key in PASSWORD_ENV.items()})
        print("Seed rows created", ", ".join(f"{name}={number}" for name, number in added.items()))
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
