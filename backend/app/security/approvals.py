from datetime import timezone
from decimal import Decimal
from hashlib import sha256
import json


def refund_action(approval, refund, customer_id: str) -> dict:
    expires = approval.expires_at
    iso_utc = expires.replace(tzinfo=None) if expires.tzinfo is None else expires.astimezone(timezone.utc).replace(tzinfo=None)
    return {
        "version": 1,
        "action": "record_simulated_refund",
        "approval_id": str(approval.id),
        "conversation_id": str(approval.conversation_id) if approval.conversation_id else None,
        "requested_by": approval.requested_by,
        "customer_id": customer_id,
        "order_id": refund.order_id,
        "refund_id": refund.id,
        "amount": format(Decimal(refund.amount), ".2f"),
        "currency": refund.currency,
        "expires_at": iso_utc.isoformat(timespec="microseconds") + "Z",
    }


def action_hash(payload: dict) -> str:
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
