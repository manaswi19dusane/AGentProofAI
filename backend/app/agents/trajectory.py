from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter
from uuid import UUID, uuid4

from pydantic import BaseModel

from app.agents.models import AgentError
from app.agents.security import Principal, Reviewer
from app.security.schemas import Finding, request_id


class Event(BaseModel):
    event_id: UUID
    trace_id: UUID
    request_id: UUID
    conversation_id: UUID
    parent_event_id: UUID | None
    node_name: str
    event_type: str
    timestamp: datetime
    duration_ms: float
    status: str
    sanitized_metadata: dict
    security: Finding | None = None


class Trajectory(BaseModel):
    trace_id: UUID
    request_id: UUID
    conversation_id: UUID
    events: list[Event]


@dataclass
class RunContext:
    principal: Principal
    conversation_id: UUID
    timeout: float
    reviewer: Reviewer | None = None
    decision: str | None = None
    approval_receipt: dict | None = None
    request_id: UUID = field(default_factory=lambda: request_id.get() or uuid4())
    trace_id: UUID = field(default_factory=uuid4)
    started: float = field(default_factory=perf_counter)
    events: list[Event] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)

    def remaining(self) -> float:
        time = self.timeout - (perf_counter() - self.started)
        if time <= 0:
            raise AgentError("agent_timeout", "The agent execution budget expired.", 504)
        return time

    def event(self, node: str, kind: str, *, start: float | None = None, status: str = "ok",
              security: Finding | None = None, **metadata) -> None:
        # Call sites pass operational identifiers and enums only, never raw prompts.
        self.events.append(Event(
            event_id=uuid4(), trace_id=self.trace_id, request_id=self.request_id,
            conversation_id=self.conversation_id, parent_event_id=self.events[-1].event_id if self.events else None,
            node_name=node, event_type=kind, timestamp=datetime.now(timezone.utc),
            duration_ms=round((perf_counter() - start) * 1000, 3) if start is not None else 0.0,
            status=status, sanitized_metadata=metadata, security=security,
        ))

    def record_usage(self, usage: dict[str, int] | None) -> None:
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            value = (usage or {}).get(key)
            if isinstance(value, int) and value >= 0:
                self.usage[key] = self.usage.get(key, 0) + value


class TraceStore:
    def __init__(self, limit: int):
        self.limit = limit
        self.entries: OrderedDict[UUID, tuple[int, Trajectory]] = OrderedDict()
        self.lock = Lock()

    def save(self, run: RunContext) -> None:
        trace = Trajectory(trace_id=run.trace_id, request_id=run.request_id,
                           conversation_id=run.conversation_id, events=run.events.copy())
        with self.lock:
            self.entries[run.trace_id] = (run.principal.user_id, trace)
            while len(self.entries) > self.limit:
                self.entries.popitem(last=False)

    def get(self, trace_id: UUID, user_id: int, reviewer: Reviewer | None = None) -> Trajectory:
        with self.lock:
            item = self.entries.get(trace_id)
            if item is None or (item[0] != user_id and not (reviewer and reviewer.user_id == user_id)):
                raise AgentError("trace_not_found", "Trace not found.", 404)
            return item[1]
