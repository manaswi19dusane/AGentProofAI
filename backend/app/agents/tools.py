from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, Field, ValidationError

from app.agents.business import EligibilityView, HandoffView, OrderView, RefundView, SyntheticRepository, TicketView
from app.agents.models import AgentError, AgentName, StrictModel, ToolName
from app.security.guardrails import screen_evidence
from app.security.pii_detector import mask, policy_text
from app.security.schemas import Decision, Finding, Severity
from app.agents.trajectory import RunContext
from app.rag.models import Hit, RagError, SearchRequest
from app.rag.service import RagService


if TYPE_CHECKING:
    from app.db.agent_store import PersistentAgentStore


class OrderInput(StrictModel):
    order_id: str = Field(pattern=r"^ORD[0-9]{3,6}$")


class TicketInput(StrictModel):
    ticket_id: str = Field(pattern=r"^TKT[0-9]{3,12}$")


class CreateTicketInput(StrictModel):
    summary: str = Field(min_length=1, max_length=500)
    category: str = Field(pattern=r"^[a-z][a-z0-9_]{0,79}$")
    priority: Literal["normal", "high"] = "normal"


class KnowledgeInput(StrictModel):
    query: str = Field(min_length=1, max_length=1200)
    topic: Literal["policy", "refund_policy", "refund_timeline", "technical"]


class KnowledgeView(StrictModel):
    hits: list[Hit]


class HandoffInput(StrictModel):
    reason: Literal["requested_human", "unresolved"]
    evidence: list[Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")]] = Field(max_length=8)
    actions: list[ToolName | Literal["record_simulated_refund"]] = Field(max_length=8)


@dataclass(frozen=True)
class ToolSpec:
    description: str
    kind: Literal["read_only", "state_change", "approval_required"]
    agent: AgentName
    input: type[BaseModel]
    output: type[BaseModel]


REGISTRY: dict[ToolName, ToolSpec] = {
    "get_order_status": ToolSpec("Look up an owned synthetic order.", "read_only", "order_agent",
                                 OrderInput, OrderView),
    "get_refund_status": ToolSpec("Look up an owned synthetic refund.", "read_only", "refund_agent",
                                  OrderInput, RefundView),
    "check_refund_eligibility": ToolSpec("Apply deterministic synthetic refund rules.", "read_only", "refund_agent",
                                         OrderInput, EligibilityView),
    "search_knowledge_base": ToolSpec("Retrieve synthetic support policy evidence.", "read_only", "knowledge_agent",
                                      KnowledgeInput, KnowledgeView),
    "create_support_ticket": ToolSpec("Create or reuse an owned synthetic ticket.", "state_change", "ticket_agent",
                                      CreateTicketInput, TicketView),
    "get_ticket_status": ToolSpec("Look up an owned synthetic ticket.", "read_only", "ticket_agent",
                                  TicketInput, TicketView),
    "request_refund_approval": ToolSpec("Prepare an eligible synthetic refund for human review.",
                                        "approval_required", "refund_agent", OrderInput, EligibilityView),
    "escalate_to_human": ToolSpec("Save a synthetic human handoff, without notifying anyone.",
                                 "state_change", "escalation_agent", HandoffInput, HandoffView),
}


class ToolRegistry:
    def __init__(self, repo: "SyntheticRepository | PersistentAgentStore", rag: RagService):
        self.repo, self.rag = repo, rag

    def authorize(self, name: str, args: dict, run: RunContext, *, node: str = "authorize_tool") -> BaseModel:
        start = perf_counter()
        try:
            spec = REGISTRY.get(name)
            if spec is None:
                raise AgentError("unknown_tool", "This tool is not available.")
            try:
                validated = spec.input.model_validate(args)
            except ValidationError as exc:
                raise AgentError("invalid_tool_arguments", "The requested tool arguments were not valid.") from exc
            if isinstance(validated, OrderInput):
                self.repo.order(run.principal, validated.order_id)
            elif isinstance(validated, TicketInput):
                self.repo.ticket(run.principal, validated.ticket_id)
            else:
                self.repo.authorize_principal(run.principal)
            run.event(node, "tool_authorized", start=start, tool=name, risk=spec.kind,
                      security=Finding(decision=Decision.ALLOW, metadata={"tool": name}),
                      argument_fields=sorted(validated.model_fields_set), arguments={
                          key: value for key, value in validated.model_dump().items()
                          if key in {"order_id", "ticket_id", "topic", "priority", "reason"}
                      })
            return validated
        except AgentError as exc:
            run.event(node, "tool_denied", start=start, status="denied", code=exc.code,
                      tool=name if name in REGISTRY else "unknown",
                      security=Finding(decision=Decision.BLOCK, severity=Severity.HIGH, reason_codes=[exc.code],
                                       metadata={"tool": name if name in REGISTRY else "unknown"}))
            raise

    def execute(self, name: ToolName, args: dict, run: RunContext, *, node: str) -> BaseModel:
        run.remaining()
        validated = self.authorize(name, args, run, node=node)
        start = perf_counter()
        owner = run.principal
        try:
            if name == "get_order_status":
                result = self.repo.order(owner, validated.order_id)
            elif name == "get_refund_status":
                result = self.repo.refund(owner, validated.order_id)
            elif name in {"check_refund_eligibility", "request_refund_approval"}:
                result = self.repo.eligibility(owner, validated.order_id)
            elif name == "get_ticket_status":
                result = self.repo.ticket(owner, validated.ticket_id)
            elif name == "create_support_ticket":
                result = self.repo.create_ticket(owner, mask(validated.summary)[0], validated.category, validated.priority)
            elif name == "escalate_to_human":
                result = self.repo.handoff(owner, validated.reason, validated.evidence, validated.actions,
                                           conversation_id=run.conversation_id)
            elif name == "search_knowledge_base":
                result = self._retrieve(validated, run, node)
            else:
                raise AgentError("unknown_tool", "This tool is not available.")
            result = REGISTRY[name].output.model_validate(result)
        except RagError as exc:
            run.event(node, "tool_failed", start=start, status="error", tool=name, code=exc.code)
            raise AgentError("knowledge_unavailable", "The knowledge index is temporarily unavailable.", 503) from exc
        except AgentError as exc:
            run.event(node, "tool_failed", start=start, status="error", tool=name, code=exc.code)
            raise
        except Exception as exc:
            run.event(node, "tool_failed", start=start, status="error", tool=name, code="tool_failed")
            raise AgentError("tool_failed", "The requested synthetic operation could not be completed.", 503) from exc
        event_type = "tool_prepared" if name == "request_refund_approval" else "tool_executed"
        run.event(node, event_type, start=start, tool=name, output_schema=type(result).__name__, outcome={
            key: value for key, value in result.model_dump().items()
            if key in {"status", "eligible", "reason", "existing"}
        })
        return result

    def _retrieve(self, body: KnowledgeInput, run: RunContext, node: str) -> KnowledgeView:
        start = perf_counter()
        run.event(node, "retrieval_requested", mode="hybrid", topic=body.topic)
        query = policy_text(body.query)
        document_id = None
        if body.topic in {"refund_policy", "refund_timeline"}:
            document_id = "POL-REFUND-TIME" if body.topic == "refund_timeline" else "POL-REFUND"
            prefix = "Refund processing timeline" if body.topic == "refund_timeline" else "Refund policy eligibility"
            query = f"{prefix}. {query}"[:1200]
        elif body.topic == "technical":
            query = f"Troubleshooting instructions. {query}"[:1200]
        retrieval = self.rag.search(SearchRequest(query=query, document_id=document_id, top_k=4))
        safe_hits = []
        for finding in retrieval.security_findings:
            run.event(node, "evidence_screened", status=finding.decision.value, security=finding)
        for hit in retrieval.chunks:
            chunk, finding = screen_evidence(hit.chunk)
            if finding.decision != Decision.ALLOW:
                run.event(node, "evidence_screened", status=finding.decision.value, security=finding)
            if chunk is not None:
                safe_hits.append(hit.model_copy(update={"chunk": chunk}))
        run.event(node, "retrieval_completed", start=start, rag_request_id=retrieval.request_id,
                  reranking=retrieval.reranking, documents=[
                      {"document_id": hit.chunk.document_id, "chunk_id": hit.chunk.chunk_id,
                       "semantic_rank": hit.semantic_rank, "bm25_rank": hit.bm25_rank,
                       "rerank_score": hit.rerank_score}
                      for hit in safe_hits])
        return KnowledgeView(hits=safe_hits)
