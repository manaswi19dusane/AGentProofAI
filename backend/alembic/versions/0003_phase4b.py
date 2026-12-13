"""Bind refund approvals to their action and correlate security audit records."""

import hashlib
import json
from datetime import timezone

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "0003_phase4b"
down_revision = "0002_phase4a"
branch_labels = None
depends_on = None

APPROVAL_STATES = ("pending", "approved", "rejected")
REFUND_STATES = ("pending", "completed", "approved_simulated", "ineligible", "rejected")


def states(table, name, values):
    op.drop_constraint(name, table, type_="check")
    op.create_check_constraint(name, table, sa.column("status").in_(values))


def upgrade():
    states("approval_requests", "approvalstatus", (*APPROVAL_STATES, "expired"))
    states("refunds", "refundstatus", (*REFUND_STATES, "expired"))
    op.add_column("approval_requests", sa.Column("action_payload", sa.JSON()))
    op.add_column("approval_requests", sa.Column("action_hash", sa.String(64)))
    op.add_column("approval_requests", sa.Column("consumed_at", sa.DateTime(timezone=True)))

    db = op.get_bind()
    rows = db.execute(sa.text("""
        SELECT a.id, a.conversation_id, a.requested_by, a.expires_at, a.status, a.reviewed_at,
               r.id AS refund_id, r.order_id, r.amount, r.currency, o.customer_id
        FROM approval_requests AS a
        JOIN refunds AS r ON r.id = a.refund_id
        JOIN orders AS o ON o.id = r.order_id
    """)).mappings()
    target = sa.table("approval_requests", sa.column("id", sa.Uuid), sa.column("action_payload", sa.JSON),
                      sa.column("action_hash", sa.String), sa.column("consumed_at", sa.DateTime(timezone=True)))
    for partition in rows.partitions(100):
        updates = []
        for row in partition:
            expires = row.expires_at.astimezone(timezone.utc).replace(tzinfo=None)
            payload = {
                "version": 1, "action": "record_simulated_refund", "approval_id": str(row.id),
                "conversation_id": str(row.conversation_id) if row.conversation_id else None,
                "requested_by": row.requested_by, "customer_id": row.customer_id, "order_id": row.order_id,
                "refund_id": row.refund_id, "amount": format(row.amount, ".2f"), "currency": row.currency,
                "expires_at": expires.isoformat(timespec="microseconds") + "Z",
            }
            fingerprint = hashlib.sha256(json.dumps(
                payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            ).encode()).hexdigest()
            updates.append({"key": row.id, "action_payload": payload, "action_hash": fingerprint,
                            "consumed_at": row.reviewed_at if row.status in {"approved", "rejected"} else None})
        db.execute(target.update().where(target.c.id == sa.bindparam("key")), updates)
    op.alter_column("approval_requests", "action_payload", nullable=False)
    op.alter_column("approval_requests", "action_hash", nullable=False)

    table = "security_audit_events"
    op.add_column(table, sa.Column("request_id", sa.Uuid()))
    op.add_column(table, sa.Column("trace_id", sa.Uuid()))
    op.add_column(table, sa.Column("decision", sa.String(10), server_default="allow", nullable=False))
    op.add_column(table, sa.Column("severity", sa.String(10), server_default="info", nullable=False))
    op.add_column(table, sa.Column("reason_codes", JSONB(), server_default="[]", nullable=False))
    op.add_column(table, sa.Column("sanitized_metadata", JSONB(), server_default="{}", nullable=False))
    op.execute("UPDATE security_audit_events SET severity = 'medium', decision = 'block' WHERE outcome = 'denied'")
    for field in ("request_id", "trace_id", "decision", "severity"):
        op.create_index(f"ix_{table}_{field}", table, [field])


def downgrade():
    db = op.get_bind()
    op.execute("LOCK TABLE approval_requests, refunds, security_audit_events IN ACCESS EXCLUSIVE MODE")
    populated = db.scalar(sa.text("""
        SELECT EXISTS (SELECT 1 FROM approval_requests WHERE status = 'expired')
            OR EXISTS (SELECT 1 FROM refunds WHERE status = 'expired')
            OR EXISTS (SELECT 1 FROM security_audit_events
                       WHERE request_id IS NOT NULL OR trace_id IS NOT NULL
                          OR reason_codes <> '[]'::jsonb OR sanitized_metadata <> '{}'::jsonb)
    """))
    if populated:
        raise RuntimeError("Downgrade would discard Phase 4B data. Keep the database at head.")
    table = "security_audit_events"
    for field in ("request_id", "trace_id", "decision", "severity"):
        op.drop_index(f"ix_{table}_{field}", table_name=table)
    for field in ("request_id", "trace_id", "decision", "severity", "reason_codes", "sanitized_metadata"):
        op.drop_column(table, field)

    states("approval_requests", "approvalstatus", APPROVAL_STATES)
    states("refunds", "refundstatus", REFUND_STATES)
    for field in ("action_payload", "action_hash", "consumed_at"):
        op.drop_column("approval_requests", field)
