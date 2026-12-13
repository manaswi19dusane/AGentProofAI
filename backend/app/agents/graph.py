from datetime import datetime, timedelta, timezone
from math import isfinite
from time import perf_counter
from typing import Callable
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import ValidationError

from app.agents.business import RefundView
from app.agents.config import AgentSettings
from app.agents.models import AgentError, PendingAction, PlanDraft, RouteDecision
from app.agents.reasoning import ORDER_REF, GeminiReasoner, Reasoner, default_plan, inspect_request, required_steps, validate_plan
from app.security.guardrails import policy_output
from app.security.pii_detector import policy_text
from app.security.schemas import Decision, Finding, Severity
from app.agents.state import AgentState, ToolResult
from app.agents.tools import ToolRegistry
from app.agents.trajectory import RunContext
from app.rag.context import build_context
from app.rag.models import Chunk, Hit, ModelAnswer, RagError
from app.rag.service import validate_citations

SPECIALISTS = ("order_agent", "refund_agent", "knowledge_agent", "technical_agent", "ticket_agent", "escalation_agent")
Classifier = Callable[[str], tuple[str, float | None]]


def failed(code: str, *, denied: bool = False) -> dict:
    return {"done": True, "execution_status": "denied" if denied else "escalated",
            "escalation_reason": None if denied else code}


def clarify(answer: str) -> dict:
    return {"answer": answer, "done": True, "execution_status": "clarification"}


def business_answer(results: list[ToolResult]) -> list[str]:
    lines = []
    for item in results:
        action, data = item["action"], item["output"]
        if action == "get_order_status":
            eta = f" Estimated delivery: {data['estimated_delivery']}." if data["estimated_delivery"] else ""
            lines.append(f"Synthetic order {data['order_id']}: {data['status']}.{eta}")
        elif action == "get_refund_status":
            status = data["status"]
            detail = "no refund record" if status == "none" else status.replace("_", " ")
            reference = f" Reference: {data['reference']}." if data["reference"] else ""
            lines.append(f"Synthetic refund status for {data['order_id']}: {detail}.{reference}")
        elif action == "check_refund_eligibility":
            reason = {"no_captured_payment": "there is no captured payment",
                      "return_not_accepted": "there is no qualifying cancellation or accepted return",
                      "existing_refund": "a refund record already exists",
                      "outside_refund_window": "the refund window has closed"}.get(data["reason"])
            if data["eligible"]:
                lines.append(f"{data['order_id']} meets the demo eligibility checks.")
            else:
                lines.append(f"{data['order_id']} is not eligible for a new simulated refund: {reason}.")
        elif action == "create_support_ticket":
            verb = "Reused" if data["existing"] else "Created"
            lines.append(f"{verb} synthetic ticket {data['ticket_id']} ({data['category']}, {data['priority']} priority).")
        elif action == "get_ticket_status":
            lines.append(f"Synthetic ticket {data['ticket_id']}: {data['status']}.")
        elif action == "record_simulated_refund":
            lines.append(f"Reviewer approved simulated refund {data['reference']}. No money was moved.")
        elif action == "escalate_to_human":
            lines.append(f"Saved synthetic handoff {data['handoff_id']}. No notification was sent.")
    return lines


class Nodes:
    def __init__(self, settings: AgentSettings, classifier: Classifier, reasoner: Reasoner, tools: ToolRegistry):
        self.settings, self.classifier, self.reasoner, self.tools = settings, classifier, reasoner, tools

    def validate_input(self, state: AgentState, runtime: Runtime[RunContext]) -> dict:
        run = runtime.context
        start = perf_counter()
        finding = Finding.model_validate(state["input_security"])
        if state.get("blocked_input"):
            run.event("validate_input", "input_screened", start=start, status="denied",
                      reason="instruction_or_data_access_attempt", security=finding)
            return failed("instruction_or_data_access_attempt", denied=True)
        run.event("validate_input", "input_validated", start=start, security=finding)
        return {}

    def classify_ticket(self, state: AgentState, runtime: Runtime[RunContext]) -> dict:
        run = runtime.context
        start = perf_counter()
        try:
            run.remaining()
            category, score = self.classifier(state["message"])
            score = score if score is not None and isfinite(score) else None
            run.event("classify_ticket", "classified", start=start, category=category, model_score=score)
            return {"category": category, "classifier_score": score}
        except Exception:
            run.event("classify_ticket", "classifier_unavailable", start=start, status="error")
            return {}

    def orchestrator(self, state: AgentState, runtime: Runtime[RunContext]) -> dict:
        run = runtime.context
        start = perf_counter()
        signals = inspect_request(state["message"], state.get("order_context"))
        candidate = signals.candidate
        allowed = [candidate]
        if candidate not in {"clarification", "direct_response"}:
            allowed.append("clarification")
        if candidate == "knowledge_agent" and not signals.order_id:
            allowed.append("technical_agent")
        selected = candidate
        routed_by = "deterministic"
        previous = state.get("history", [])[-self.settings.max_history_messages:]
        budget = self.settings.max_context_tokens - 768
        history = []
        used = len(state["message"].encode("utf-8")) + 400
        for item in reversed(previous):
            if item["role"] != "user":
                continue
            text = policy_text(item["text"])
            used += len(text.encode("utf-8")) + 32
            if used > budget:
                break
            history.insert(0, {"role": "user", "text": text})
        try:
            generated = self.reasoner.route({
                "message": policy_text(state["message"]), "candidate": candidate, "permitted_agents": allowed,
                "category_hint": state.get("category"), "classifier_score": state.get("classifier_score"), "history": history,
                "has_recent_order": bool(state.get("order_context")), "recent_evidence_ids": state.get("evidence_context", []),
            }, run.remaining())
            run.record_usage(generated.usage)
            outcome = RouteDecision.model_validate(generated.value)
            if outcome.selected_agent in allowed:
                selected = outcome.selected_agent
                routed_by = self.reasoner.provider
            else:
                run.event("orchestrator", "routing_fallback", status="rejected", code="route_not_allowed")
        except (AgentError, RagError, ValidationError) as exc:
            run.event("orchestrator", "routing_fallback", status="fallback", code=getattr(exc, "code", "invalid_route"))
        run.event("orchestrator", "routed", start=start, agent=selected, intent=candidate, provider=routed_by)
        return {"selected_agent": selected, "intent": candidate}

    def planner(self, state: AgentState, runtime: Runtime[RunContext]) -> dict:
        run = runtime.context
        start = perf_counter()
        route = state["selected_agent"]
        signals = inspect_request(state["message"], state.get("order_context"))
        if signals.ambiguous:
            return clarify("Please choose one order or ticket reference to check.")
        if route == "direct_response":
            return {"answer": "I can help with synthetic orders, refunds, tickets, and support policies.", "done": True}
        if route == "clarification":
            return clarify("Could you describe what you need help with or provide the order or ticket reference?")
        needs = required_steps(route, signals, state["message"], state.get("category"), self.settings)
        if not needs:
            return clarify("Please provide the synthetic ticket ID." if route == "ticket_agent"
                           else "Please provide the synthetic order ID.")
        if len(needs) > min(self.settings.max_plan_steps, self.settings.max_steps):
            run.event("planner", "plan_rejected", start=start, status="error", code="execution_limit")
            return failed("execution_limit")
        canonical = default_plan(needs)
        plan = validate_plan(canonical, needs, self.settings.max_plan_steps)
        planned_by = "deterministic"
        if len(needs) > 1:
            try:
                generated = self.reasoner.plan({"agent": route, "permitted_actions": [n.action for n in needs]},
                                               canonical, run.remaining())
                run.record_usage(generated.usage)
                plan = validate_plan(PlanDraft.model_validate(generated.value), needs, self.settings.max_plan_steps)
                planned_by = self.reasoner.provider
            except (AgentError, RagError, ValidationError) as exc:
                run.event("planner", "plan_fallback", status="fallback", code=getattr(exc, "code", "invalid_plan"))
        run.event("planner", "plan_validated", start=start, provider=planned_by, steps=[
            {key: step[key] for key in ("step_id", "action", "agent", "dependencies")} for step in plan])
        return {"plan": plan}

    def dispatch(self, state: AgentState, runtime: Runtime[RunContext]) -> dict:
        run = runtime.context
        try:
            run.remaining()
        except AgentError:
            run.event("dispatch", "execution_stopped", status="error", code="agent_timeout")
            return failed("agent_timeout")
        if not state.get("done") and state["step_index"] < len(state["plan"]):
            if state["step_index"] >= self.settings.max_steps:
                run.event("dispatch", "execution_stopped", status="error", code="execution_limit")
                return failed("execution_limit")
            step = state["plan"][state["step_index"]]
            run.event("dispatch", "specialist_selected", agent=step["agent"])
            run.event("dispatch", "tool_selected", tool=step["action"], step_id=step["step_id"])
        return {}

    def authorize_tool(self, state: AgentState, runtime: Runtime[RunContext]) -> dict:
        step = state["plan"][state["step_index"]]
        run = runtime.context
        try:
            run.remaining()
            if step["action"] == "request_refund_approval":
                eligibility = next(item["output"] for item in state["results"]
                                   if item["action"] == "check_refund_eligibility")
                if eligibility["eligible"] and not any(
                    hit["chunk"]["document_id"] == "POL-REFUND" for hit in state["evidence"]
                ):
                    run.event("authorize_tool", "tool_denied", status="denied", tool=step["action"],
                              code="approval_requires_policy_evidence", security=Finding(
                                  decision=Decision.BLOCK, severity=Severity.HIGH,
                                  reason_codes=["approval_requires_policy_evidence"]))
                    return failed("approval_requires_policy_evidence")
            self.tools.authorize(step["action"], step["args"], run)
            return {}
        except AgentError as exc:
            return failed(exc.code, denied=exc.code == "record_unavailable")

    def execute(self, state: AgentState, runtime, node: str) -> dict:
        step = state["plan"][state["step_index"]]
        run = runtime.context
        name = step["action"]
        try:
            result = self.tools.execute(name, step["args"], run, node=node)
        except AgentError as exc:
            if exc.code == "knowledge_unavailable" and len(state["plan"]) > 1:
                return {"step_index": state["step_index"] + 1,
                        "warnings": [*state["warnings"], exc.code]}
            return failed(exc.code, denied=exc.code == "record_unavailable")
        updates = {"step_index": state["step_index"] + 1}
        if name == "request_refund_approval":
            if not result.eligible:
                return updates
            if self.settings.reviewer_secret is None:
                return failed("reviewer_not_configured")
            pending = PendingAction(
                approval_id=uuid4(), conversation_id=run.conversation_id, order_id=result.order_id,
                action_summary=f"Record a simulated refund approval for {result.order_id}; no money will move.",
                expires_at=datetime.now(timezone.utc) + timedelta(seconds=self.settings.approval_ttl_seconds),
            )
            try:
                self.tools.repo.request_approval(run.principal, pending, trace_id=run.trace_id)
            except AgentError as exc:
                run.event(node, "tool_failed", status="error", tool=name, code=exc.code)
                return failed(exc.code, denied=exc.code == "record_unavailable")
            run.event(node, "tool_executed", status="pending", tool=name, outcome={"status": "pending"})
            run.event(node, "approval_requested", status="pending", approval_id=str(pending.approval_id),
                      security=Finding(decision=Decision.ESCALATE, reason_codes=["review_required"],
                                       metadata={"approval_id": str(pending.approval_id)}))
            return {**updates, "pending": pending.model_dump(mode="json"), "approval_status": "pending",
                    "completed_actions": [*state["completed_actions"], {
                        "name": name, "reference": result.order_id, "outcome": "executed",
                    }]}

        out = result.model_dump(mode="json")
        if name == "search_knowledge_base":
            updates["evidence"] = out["hits"]
            if not out["hits"]:
                updates["warnings"] = [*state["warnings"], "insufficient_evidence"]
        else:
            updates["results"] = [*state["results"], {"action": name, "output": out}]
        if name == "get_order_status":
            updates["order_context"] = out["order_id"]
        reference = None if name == "search_knowledge_base" else (
            out.get("reference") or out.get("ticket_id") or out.get("handoff_id") or out.get("order_id"))
        updates["completed_actions"] = [*state["completed_actions"], {
            "name": name, "reference": reference, "outcome": "existing" if out.get("existing") else "executed",
        }]
        if name == "escalate_to_human":
            updates.update(failed("requested_human"))
        return updates

    def human_approval(self, state: AgentState, runtime: Runtime[RunContext]) -> dict:
        # LangGraph re-enters this node on resume; nothing before interrupt writes.
        pending = PendingAction.model_validate(state["pending"])
        response = interrupt(pending.model_dump(mode="json"))
        start = perf_counter()
        run = runtime.context
        expected = {"approval_id": str(pending.approval_id), "decision": run.decision}
        if (run.reviewer is None or run.reviewer.user_id == run.principal.user_id
                or run.conversation_id != pending.conversation_id or response != expected
                or run.decision not in {"approve", "reject"}
                or (run.approval_receipt is None and pending.expires_at <= datetime.now(timezone.utc))):
            run.event("human_approval", "approval_invalid", start=start, status="denied")
            return {**failed("approval_invalid", denied=True), "pending": None, "approval_status": None}
        try:
            run.remaining()
            refund = (RefundView.model_validate(run.approval_receipt) if run.approval_receipt is not None
                      else self.tools.repo.resolve_approval(run, pending))
        except AgentError as exc:
            run.event("human_approval", "approval_action_failed", start=start, status="error", code=exc.code)
            return {**failed(exc.code), "pending": None, "approval_status": None}
        if run.decision == "reject":
            run.event("human_approval", "approval_rejected", start=start, status="rejected",
                      security=Finding(decision=Decision.ALLOW, metadata={"review": "reject"}))
            return {"pending": None, "approval_status": "rejected", "execution_status": "rejected", "done": True}
        run.event("human_approval", "approval_consumed", start=start, status="simulated",
                  action="record_simulated_refund", approval_id=str(pending.approval_id),
                  security=Finding(decision=Decision.ALLOW, metadata={"review": "approve"}))
        return {"pending": None, "approval_status": "approved",
                "results": [*state["results"], {"action": "record_simulated_refund",
                                                "output": refund.model_dump(mode="json")}],
                "completed_actions": [*state["completed_actions"], {
                    "name": "record_simulated_refund", "reference": refund.reference, "outcome": "simulated",
                }]}

    def generate_response(self, state: AgentState, runtime: Runtime[RunContext]) -> dict:
        run = runtime.context
        if state["execution_status"] in {"denied", "rejected"} or not state["evidence"]:
            return {}
        start = perf_counter()
        try:
            hits = [Hit.model_validate(item) for item in state["evidence"]]
            reserve = self.reasoner.gemini.settings.output_tokens if isinstance(self.reasoner, GeminiReasoner) else 768
            context = build_context(policy_text(state["message"]), hits, self.settings.max_context_tokens, reserve)
            if not context.evidence:
                return {"warnings": [*state["warnings"], "context_budget_exhausted"]}
            for attempt in range(self.settings.security_max_retries + 1):
                generated = self.reasoner.grounded(context.messages, run.remaining())
                run.record_usage(generated.usage)
                run.remaining()
                response = ModelAnswer.model_validate(generated.value)
                clean, finding = policy_output(response.answer)
                if finding.decision != Decision.ESCALATE:
                    try:
                        validate_citations(response, context.evidence)
                    except ValueError:
                        finding = Finding(decision=Decision.ESCALATE, severity=Severity.HIGH,
                                          reason_codes=["invalid_citation"])
                run.event("generate_response", "output_screened", start=start, security=finding, attempt=attempt + 1)
                if finding.decision != Decision.ESCALATE:
                    response = response.model_copy(update={"answer": clean, "escalation_reason": None})
                    return {"policy_draft": response.model_dump(mode="json"),
                            "response_evidence": [chunk.model_dump(mode="json") for chunk in context.evidence]}
            return {"warnings": [*state["warnings"], "policy_response_not_verified"]}
        except (AgentError, RagError, ValidationError) as exc:
            code = getattr(exc, "code", "invalid_policy_output")
            run.event("generate_response", "generation_failed", start=start, status="error", code=code)
            return {"warnings": [*state["warnings"], code]}

    def verify_response(self, state: AgentState, runtime: Runtime[RunContext]) -> dict:
        run = runtime.context
        start = perf_counter()
        status = state["execution_status"]
        reason = state.get("escalation_reason")
        warnings = state["warnings"].copy()
        citations = []
        lines = [state["answer"]] if state.get("answer") else []
        if status == "denied":
            lines = ["I can't provide the requested information or bypass the support authorization checks."]
        else:
            lines.extend(business_answer(state["results"]))
            if status == "rejected":
                lines.append("The reviewer rejected the simulated refund request. No refund was issued.")
            if state.get("policy_draft"):
                draft = ModelAnswer.model_validate(state["policy_draft"])
                evidence = [Chunk.model_validate(item) for item in state["response_evidence"]]
                try:
                    if draft.evidence_status != "supported" or draft.requires_escalation:
                        raise ValueError("The policy response was insufficient.")
                    citations = [item.model_dump(mode="json") for item in validate_citations(draft, evidence)]
                    lines.append(draft.answer)
                except ValueError:
                    warnings.append("policy_response_not_verified")
            if warnings and status == "completed":
                status, reason = "escalated", warnings[0]
            if status == "completed" and not self.settings.enable_human_approval and (
                state["selected_agent"] == "refund_agent" and any(
                    item["action"] == "check_refund_eligibility" and item["output"]["eligible"]
                    for item in state["results"])):
                status, reason = "escalated", "human_approval_disabled"
            if not lines:
                status, reason = "escalated", reason or "insufficient_evidence"
                lines.append("I could not verify enough information to resolve this request.")
        run.event("verify_response", "response_verified", start=start, status="blocked" if warnings else "ok",
                  security=Finding(decision=Decision.ESCALATE, severity=Severity.MEDIUM,
                                   reason_codes=["security_escalation"]) if status == "escalated" else None,
                  citation_ids=[citation["chunk_id"] for citation in citations], warnings=warnings)
        return {"execution_status": status, "escalation_reason": reason, "citations": citations,
                "answer": "\n\n".join(lines)}

    def finalize(self, state: AgentState, runtime: Runtime[RunContext]) -> dict:
        run = runtime.context
        status = state["execution_status"]
        answer = state["answer"]
        actions = state["completed_actions"].copy()
        if status == "escalated" and not any(action["name"] == "escalate_to_human" for action in actions):
            try:
                handoff = self.tools.execute("escalate_to_human", {
                    "reason": "unresolved", "evidence": [item["document_id"] for item in state["citations"]],
                    "actions": [item["name"] for item in actions],
                }, run, node="escalation_agent")
                actions.append({"name": "escalate_to_human", "reference": handoff.handoff_id, "outcome": "executed"})
                answer += f"\n\nSaved synthetic handoff {handoff.handoff_id}. No notification was sent."
            except AgentError:
                answer += "\n\nHuman review is recommended; no handoff was saved."
        history = state.get("history", []).copy()
        if status != "denied":
            history.extend([{"role": "user", "text": state["message"][:500]},
                            {"role": "assistant", "text": answer[:500]}])
        run.event("finalize", "response_completed", status=status)
        return {"answer": answer, "completed_actions": actions,
                "history": history[-self.settings.max_history_messages:],
                "evidence_context": [item["document_id"] for item in state["citations"]]}

    def build(self, checkpointer):
        graph = StateGraph(AgentState, context_schema=RunContext)
        for name in ("validate_input", "classify_ticket", "orchestrator", "planner", "dispatch",
                     "authorize_tool", "human_approval", "generate_response", "verify_response", "finalize"):
            graph.add_node(name, getattr(self, name))
        for specialist in SPECIALISTS:
            def handler(state: AgentState, runtime: Runtime[RunContext], node=specialist):
                return self.execute(state, runtime, node)

            graph.add_node(specialist, handler)
            graph.add_conditional_edges(specialist, lambda s: "human_approval" if s.get("pending") else "dispatch",
                                        ["human_approval", "dispatch"])
        graph.add_edge(START, "validate_input")
        graph.add_conditional_edges("validate_input", lambda s: "verify_response" if s.get("done") else "classify_ticket",
                                    ["verify_response", "classify_ticket"])
        graph.add_edge("classify_ticket", "orchestrator")
        graph.add_edge("orchestrator", "planner")
        graph.add_edge("planner", "dispatch")
        graph.add_conditional_edges("dispatch", lambda s: (
            "generate_response" if s.get("done") or s["step_index"] >= len(s["plan"]) else "authorize_tool"),
            ["generate_response", "authorize_tool"])
        graph.add_conditional_edges("authorize_tool", lambda s: (
            "verify_response" if s.get("done") else s["plan"][s["step_index"]]["agent"]),
            ["verify_response", *SPECIALISTS])
        graph.add_edge("human_approval", "dispatch")
        graph.add_edge("generate_response", "verify_response")
        graph.add_edge("verify_response", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile(checkpointer=checkpointer)
