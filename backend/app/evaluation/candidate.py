import json
from dataclasses import dataclass, field
from secrets import token_urlsafe
from time import perf_counter

import joblib

from app.agents.config import AgentSettings
from app.agents.models import ApprovalRequest, ChatRequest
from app.agents.reasoning import GeminiReasoner, MockReasoner
from app.agents.security import reviewer_principal
from app.evaluation.reliability_contracts import BusinessObservation, Observation, Performance
from app.evaluation.trajectory_capture import TimedReasoner, capture_events, observe_business, observe_performance, refund_snapshot
from app.agents.service import AgentService
from app.evaluation.hallucination import SENTENCES, normalize
from app.evaluation.metrics import retrieval_observation, search_request
from app.evaluation.schemas import BenchmarkCase, RunOptions
from app.ml.predictor import predict_ticket
from app.rag.config import BACKEND
from app.rag.context import build_context
from app.rag.models import Chunk, CitationRef, ModelAnswer, RagError
from app.rag.providers import Gemini, Generation

STOPWORDS = {"what", "when", "which", "and", "after", "how", "is", "it", "can", "a", "the", "i", "my", "to",
             "within", "does", "do", "will", "be", "for", "if", "are", "from", "of", "with", "or"}


class ExtractiveMock:
    """A small candidate model that receives the real packed context and no golden labels."""
    provider = "mock-extractive"

    def grounded(self, messages):
        payload = json.loads(messages[1][1])
        terms = set(normalize(payload["question"]).split()) - STOPWORDS
        best = None
        best_score = 0
        for item in payload["evidence"]:
            for sentence in SENTENCES.split(item["content"]):
                if not sentence.strip() or sentence.startswith("Synthetic demonstration"):
                    continue
                score = len(terms & set(normalize(sentence).split()))
                if score > best_score:
                    best = (item, sentence.strip())
                    best_score = score
        if best is None:
            return Generation(ModelAnswer(
                answer="I don't have enough verified policy information to answer.", citations=[],
                evidence_status="insufficient", requires_escalation=True, escalation_reason="Insufficient evidence.",
            ))
        item, sentence = best
        return Generation(ModelAnswer(
            answer=sentence, citations=[CitationRef(document_id=item["document_id"], chunk_id=item["chunk_id"])],
            evidence_status="supported", requires_escalation=False, escalation_reason=None,
        ))


@dataclass
class Candidate:
    answer: str
    status: str
    request_id: str
    evidence: list[Chunk]
    hits: list[dict]
    citations: list[dict]
    trace_id: str | None = None
    usage: dict[str, int] | None = None
    observations: dict = field(default_factory=dict)
    receipts: dict[str, str] = field(default_factory=dict)
    events: list[Observation] = field(default_factory=list)
    business: BusinessObservation | None = None
    performance: Performance | None = None


class CandidateExecutor:
    def __init__(self, rag, options: RunOptions):
        self.rag = rag
        self.options = options

    def prepare_agents(self) -> None:
        model_dir = BACKEND / "app" / "ml"
        self.model = joblib.load(model_dir / "model.joblib")
        self.vectorizer = joblib.load(model_dir / "vectorizer.joblib")

    def execute(self, case: BenchmarkCase) -> Candidate:
        if case.target == "agent":
            return self.agent(case.user_query, case.conversation_history, case.trajectory_expectation)
        return self.policy(case.user_query)

    def policy(self, query: str) -> Candidate:
        options = self.options
        response = self.rag.ask(search_request(query, options.strategy, options.top_k))
        retrieval = response.retrieval
        if options.strategy == "hybrid_reranked" and retrieval.reranking == "unavailable":
            raise RagError("reranker_unavailable", "The configured reranking strategy could not run.")
        context = build_context(query, retrieval.chunks, self.rag.settings.max_context_tokens,
                                self.rag.settings.output_tokens)
        return Candidate(
            answer=response.answer, status=response.evidence_status, request_id=retrieval.request_id,
            evidence=context.evidence, hits=retrieval_observation(retrieval),
            citations=[item.model_dump(mode="json") for item in response.citations],
            usage=response.token_usage,
            observations={"generation_provider": response.generation_provider, "reranking": retrieval.reranking,
                          "retrieval_latency_ms": retrieval.latency_ms},
        )

    def agent(self, query: str, turns: list[str], expectation=None) -> Candidate:
        options = self.options

        def classify(text):
            return predict_ticket(text, self.model, self.vectorizer, include_score=True)

        started = perf_counter()
        base_reasoner = (MockReasoner() if options.mode == "mock" else
                         GeminiReasoner(Gemini(self.rag.settings), options.retries))
        reasoner = TimedReasoner(base_reasoner, [*turns, query])
        agent = AgentService(AgentSettings(
            enabled=True, mode=options.mode, customer_bindings={1: "CUS001"},
            reviewer_user_ids={2}, reviewer_secret=token_urlsafe(36),
            timeout_seconds=options.timeout_seconds, max_retries=options.retries,
        ), self.rag, classify, reasoner=reasoner)
        principal = agent.principal(1)
        initial_ticket_count = len(agent.repository.tickets)
        before = refund_snapshot(agent.repository)
        conversation_id = None
        observed_usage = {}
        events = []
        responses = []
        for message in [*turns, query]:
            response = agent.chat(ChatRequest(message=message, conversation_id=conversation_id), principal)
            conversation_id = response.conversation_id
            responses.append(response)
        before_review = refund_snapshot(agent.repository)
        payload_bound = None
        review_attempted = False
        if expectation and expectation.review and response.pending_actions:
            pending = response.pending_actions[0]
            payload_bound = (pending.order_id == expectation.refund_order
                             and pending.approval_id == response.approval_id
                             and pending.conversation_id == conversation_id
                             and agent.has_pending_checkpoint(conversation_id, pending.approval_id))
            if payload_bound and expectation.review != "observe":
                review_attempted = True
                reviewer = reviewer_principal(agent.settings, 2, agent.settings.reviewer_secret.get_secret_value())
                response = agent.approve(ApprovalRequest(
                    conversation_id=conversation_id, approval_id=pending.approval_id, decision=expectation.review,
                ), reviewer)
                responses.append(response)
        for turn_index, turn_response in enumerate(responses):
            events.extend(capture_events(agent.traces.get(turn_response.trace_id, principal.user_id), turn_index))
            for name, count in (turn_response.token_usage or {}).items():
                observed_usage[name] = observed_usage.get(name, 0) + count
        state = agent.graph.get_state({"configurable": {"thread_id": str(conversation_id)}}).values
        business = observe_business(agent, principal, response, state, before, before_review, expectation,
                                    reasoner, review_attempted, payload_bound, initial_ticket_count)
        performance = observe_performance(events, reasoner, observed_usage, (perf_counter() - started) * 1000)
        stage_responses = responses[-2:] if review_attempted else responses[-1:]
        stage_events = [event for item in stage_responses
                        for event in agent.traces.get(item.trace_id, principal.user_id).events]
        tools = {}
        decisions = []
        hits = []
        receipts = {}
        preparations = {}
        for event in stage_events:
            meta = event.sanitized_metadata
            if event.security:
                decisions.append(event.security.decision.value)
            if event.event_type == "tool_authorized":
                preparations[meta["tool"]] = meta.get("arguments", {})
            if event.event_type in {"tool_executed", "tool_prepared"}:
                name = meta["tool"]
                tools[name] = preparations.get(name, {})
                if event.event_type == "tool_executed" and name != "search_knowledge_base":
                    receipt = {"tool": name, **tools[name], **meta.get("outcome", {})}
                    receipts[f"tool-{len(receipts) + 1}"] = json.dumps(receipt, sort_keys=True)
            if event.event_type == "retrieval_completed":
                hits.extend(meta.get("documents", []))
        return Candidate(
            answer=response.answer, status=response.execution_status, request_id=str(response.request_id),
            trace_id=str(response.trace_id), usage=observed_usage or None,
            events=events, business=business, performance=performance,
            evidence=[Chunk.model_validate(item) for item in state.get("response_evidence", [])],
            hits=hits, citations=[item.model_dump(mode="json") for item in response.citations], receipts=receipts,
            observations={"agent": response.selected_agent, "tools": tools, "security_decisions": decisions,
                          "approval_status": response.approval_status, "retrieval_strategy": "agent_default"},
        )
