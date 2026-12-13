from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter
from uuid import UUID, uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from langsmith import tracing_context

from app.agents.business import SyntheticRepository
from app.agents.config import AgentSettings
from app.agents.graph import Classifier, Nodes
from app.agents.models import AgentError, AgentResponse, ApprovalRequest, ChatRequest, PendingAction
from app.agents.reasoning import ORDER_REF, GeminiReasoner, MockReasoner, Reasoner
from app.agents.security import Principal, Reviewer, customer_principal
from app.agents.tools import ToolRegistry
from app.agents.trajectory import RunContext, TraceStore
from app.db.agent_store import PersistentAgentStore
from app.rag.providers import Gemini
from app.rag.service import RagService
from app.security.guardrails import input_screen
from app.security.schemas import Decision


@dataclass
class Conversation:
    principal: Principal
    lock: Lock = field(default_factory=Lock)
    turns: int = 0
    pending: PendingAction | None = None
    consumed: set[UUID] = field(default_factory=set)
    closed: bool = False


class AgentService:
    def __init__(self, settings: AgentSettings, rag: RagService, classifier: Classifier,
                 *, reasoner: Reasoner | None = None, repository: SyntheticRepository | None = None,
                 storage: PersistentAgentStore | None = None):
        self.settings, self.rag = settings, rag
        self.storage = storage
        self.repository = storage if storage is not None else (repository or SyntheticRepository())
        if reasoner is None:
            reasoner = (MockReasoner() if settings.mode == "mock" else
                        GeminiReasoner(Gemini(rag.settings), settings.max_retries))
        self.reasoner = reasoner
        self.traces = storage if storage is not None else TraceStore(settings.trace_limit)
        self.checkpointer = InMemorySaver()
        self.graph = Nodes(settings, classifier, reasoner, ToolRegistry(self.repository, rag)).build(self.checkpointer)
        self._conversations: dict[UUID, Conversation] = {}
        self._lock = Lock()

    def _config(self, key: UUID) -> dict:
        return {"configurable": {"thread_id": str(key)}, "recursion_limit": self.settings.max_steps * 4 + 16}

    def _lookup(self, key: UUID, principal: Principal | None = None) -> Conversation:
        with self._lock:
            entry = self._conversations.get(key)
        if entry is None and principal is not None and self.storage is not None:
            self.storage.check_conversation(principal, key)
            raise AgentError("conversation_checkpoint_unavailable", "Start a new conversation to continue.", 409)
        if entry is None or (principal is not None and entry.principal != principal):
            raise AgentError("conversation_not_found", "Conversation not found.", 404)
        return entry

    def _new(self, principal: Principal) -> tuple[UUID, Conversation]:
        with self._lock:
            if len(self._conversations) >= self.settings.max_conversations:
                raise AgentError("conversation_capacity", "The development conversation store is full.", 503)
            key, entry = uuid4(), Conversation(principal)
            if self.storage is not None:
                self.storage.create_conversation(principal, key)
            self._conversations[key] = entry
            return key, entry

    def chat(self, body: ChatRequest, principal: Principal) -> AgentResponse:
        if self.principal(principal.user_id) != principal:
            raise AgentError("agent_access_denied", "The customer binding is unavailable.", 403)
        key, entry = (body.conversation_id, self._lookup(body.conversation_id, principal)
                      ) if body.conversation_id else self._new(principal)
        if not entry.lock.acquire(blocking=False):
            raise AgentError("conversation_busy", "Another request is running in this conversation.", 409)
        try:
            if entry.closed:
                raise AgentError("conversation_closed", "Start a new conversation after the previous execution failed.", 409)
            if entry.pending:
                if self.storage is not None:
                    state = self.storage.approval_state(principal, entry.pending)
                    if state == "expired":
                        raise AgentError("approval_expired", "The approval expired. Start a new conversation.", 409)
                    if state != "pending":
                        entry.closed = True
                        raise AgentError("conversation_closed", "The request was reviewed. Start a new conversation.", 409)
                if entry.pending.expires_at <= datetime.now(timezone.utc):
                    raise AgentError("approval_expired", "The approval expired. Start a new conversation.", 409)
                raise AgentError("approval_pending", "Wait for the pending review or start a different conversation.", 409)
            if entry.turns >= self.settings.max_turns:
                raise AgentError("conversation_limit", "This conversation reached the turn limit. Start a new one.", 409)
            config = self._config(key)
            saved = self.graph.get_state(config).values if entry.turns else {}
            clean, finding = input_screen(" ".join(body.message.split()))
            blocked = finding.decision == Decision.BLOCK
            if blocked:
                clean = "[blocked input]"
            explicit_order = ORDER_REF.search(clean)
            history = saved.get("history", [])
            last_order = saved.get("order_context")
            if explicit_order and explicit_order.group().upper() != last_order:
                last_order = None
            entry.turns += 1
            run = RunContext(principal=principal, conversation_id=key, timeout=self.settings.timeout_seconds)
            run.event("chat", "request_received", mode=self.reasoner.provider, continued=bool(body.conversation_id))
            return self._invoke({
                "message": clean, "input_security": finding.model_dump(mode="json"), "blocked_input": blocked,
                "history": history, "order_context": last_order, "evidence_context": saved.get("evidence_context", []),
                "category": None, "classifier_score": None, "selected_agent": "direct_response", "intent": "",
                "plan": [], "step_index": 0, "results": [], "completed_actions": [], "pending": None,
                "approval_status": None, "evidence": [], "response_evidence": [], "policy_draft": None,
                "warnings": [], "citations": [], "answer": "", "escalation_reason": None,
                "execution_status": "completed", "done": False,
            }, config, entry, run, message=clean)
        finally:
            entry.lock.release()

    def principal(self, user_id: int) -> Principal:
        if self.storage is not None:
            return self.storage.customer_principal(user_id)
        return customer_principal(self.settings, user_id)

    def has_pending_checkpoint(self, conversation_id: UUID, approval_id: UUID) -> bool:
        with self._lock:
            entry = self._conversations.get(conversation_id)
        pending = entry.pending if entry else None
        return pending is not None and pending.approval_id == approval_id

    def approve(self, body: ApprovalRequest, reviewer: Reviewer) -> AgentResponse:
        if (not self.settings.enable_human_approval or self.settings.reviewer_secret is None
                or (self.storage is None and reviewer.user_id not in self.settings.reviewer_user_ids)):
            raise AgentError("reviewer_required", "An authorized reviewer is required.", 403)
        entry = self._lookup(body.conversation_id)
        if reviewer.user_id == entry.principal.user_id:
            raise AgentError("self_approval_denied", "A requester cannot approve their own action.", 403)
        if not entry.lock.acquire(blocking=False):
            raise AgentError("conversation_busy", "Another request is running in this conversation.", 409)
        try:
            if body.approval_id in entry.consumed:
                raise AgentError("approval_consumed", "This approval was already used.", 409)
            pending = entry.pending
            if pending is None or pending.approval_id != body.approval_id:
                raise AgentError("approval_not_found", "No matching pending approval exists.", 404)
            if self.storage is None and pending.expires_at <= datetime.now(timezone.utc):
                raise AgentError("approval_expired", "This approval expired.", 409)
            if self.principal(entry.principal.user_id) != entry.principal:
                raise AgentError("agent_access_denied", "The original customer binding is unavailable.", 403)
            run = RunContext(principal=entry.principal, conversation_id=body.conversation_id,
                             timeout=self.settings.timeout_seconds, reviewer=reviewer, decision=body.decision)
            run.event("approve", "review_received", decision=body.decision, approval_id=str(body.approval_id))
            # A transient database failure leaves the paused graph untouched. After
            # commit, LangGraph only reads the persisted outcome from the server runtime.
            if self.storage is not None:
                run.approval_receipt = self.storage.resolve_approval(run, pending).model_dump(mode="json")
            entry.consumed.add(body.approval_id)
            entry.pending = None
            return self._invoke(Command(resume={"approval_id": str(body.approval_id), "decision": body.decision}),
                                self._config(body.conversation_id), entry, run)
        finally:
            entry.lock.release()

    def _invoke(self, command, config: dict, entry: Conversation, run: RunContext, *, message: str | None = None) -> AgentResponse:
        terminal_status = "escalated"
        try:
            with tracing_context(enabled=False):
                output = self.graph.invoke(command, config=config, context=run)
            if output.get("__interrupt__"):
                pending = PendingAction.model_validate(output["__interrupt__"][0].value)
                entry.pending = pending
                answer = f"Reviewer approval is required for {pending.order_id}. No refund has been issued."
                status, state = "pending_approval", output
            else:
                entry.pending = None
                answer, status, state = output["answer"], output["execution_status"], output
            response = AgentResponse(
                request_id=run.request_id, conversation_id=run.conversation_id, trace_id=run.trace_id,
                answer=answer, ticket_category=state.get("category"), classifier_score=state.get("classifier_score"),
                selected_agent=state["selected_agent"], execution_status=status, citations=state.get("citations", []),
                completed_actions=state.get("completed_actions", []), pending_actions=[entry.pending] if entry.pending else [],
                approval_id=entry.pending.approval_id if entry.pending else None, approval_status=state.get("approval_status"),
                requires_human_approval=entry.pending is not None, requires_escalation=status == "escalated",
                escalation_reason=state.get("escalation_reason"), latency_ms=round((perf_counter() - run.started) * 1000, 3),
                token_usage=run.usage or None, execution_mode=self.reasoner.provider,
            )
            if status == "pending_approval":
                run.event("human_approval", "workflow_paused", status="pending")
            terminal_status = status
        except Exception as exc:
            entry.closed = True
            terminal_status = "failed"
            code = "recursion_limit" if isinstance(exc, GraphRecursionError) else "workflow_failed"
            run.event("graph", "workflow_failed", status="error", code=code)
            response = AgentResponse(
                request_id=run.request_id, conversation_id=run.conversation_id, trace_id=run.trace_id,
                answer="The workflow did not finish. Please ask human support to verify the outcome.",
                ticket_category=None, selected_agent="escalation_agent", execution_status="escalated",
                citations=[], completed_actions=[], pending_actions=[], requires_human_approval=False,
                requires_escalation=True, escalation_reason=code,
                latency_ms=round((perf_counter() - run.started) * 1000, 3),
                token_usage=run.usage or None, execution_mode=self.reasoner.provider,
            )
        finally:
            run.event("graph", "execution_finished", start=run.started, status=terminal_status,
                      token_usage=run.usage.copy())
        try:
            if self.storage is not None:
                self.storage.save_run(run, response, message, trace_enabled=self.settings.enable_tracing)
            elif self.settings.enable_tracing:
                self.traces.save(run)
        except AgentError:
            entry.closed = True
            raise
        return response

    def health(self) -> dict:
        rag = self.rag.health()
        status = "degraded" if rag["index"] != "ready" else "ready"
        llm = "mock" if self.settings.mode == "mock" else rag["llm"]
        if self.settings.mode == "gemini":
            if llm != "configured_not_checked":
                status = "degraded"
            elif status == "ready":
                status = "unverified"
        return {
            "status": status,
            "llm": llm,
            "execution_mode": self.reasoner.provider,
            "checkpoint": self.settings.checkpoint_mode,
            "survives_restart": False,
            "approvals_available": bool(self.settings.enable_human_approval and self.settings.reviewer_secret is not None
                                        and (self.storage is not None or self.settings.reviewer_user_ids)),
            "tracing": self.settings.enable_tracing,
            "tools": "database" if self.storage is not None else "synthetic_local",
            "rag": rag,
        }
