import re
from time import perf_counter
from uuid import UUID

from app.evaluation.hallucination import contains
from app.evaluation.reliability_contracts import BusinessObservation, Observation, Performance, PlanStep
from app.security.pii_detector import EMAIL

SYMBOL = re.compile(r"^[A-Za-z0-9_.:-]{1,96}$")
ARGUMENTS = {"order_id": re.compile(r"^ORD[0-9]{3,6}$"), "ticket_id": re.compile(r"^TKT[0-9]{3,12}$"),
             "topic": re.compile(r"^(policy|refund_policy|refund_timeline|technical)$"),
             "priority": re.compile(r"^(normal|high)$"), "reason": re.compile(r"^(requested_human|unresolved)$")}
OUTCOMES = {"status", "eligible", "reason", "existing"}
SYNTHETIC_EMAIL_SUFFIXES = (".test", ".example", ".invalid")


def symbol(value):
    return value if isinstance(value, str) and SYMBOL.fullmatch(value) else None


def capture_events(trajectory, turn):
    for event in trajectory.events:
        meta = event.sanitized_metadata
        arguments = {key: value for key, pattern in ARGUMENTS.items()
                     if isinstance(value := meta.get("arguments", {}).get(key), str) and pattern.fullmatch(value)}
        outcome = {key: value for key in OUTCOMES
                   if isinstance(value := meta.get("outcome", {}).get(key), bool) or symbol(value)}
        yield Observation(
            event_id=event.event_id, trace_id=event.trace_id, turn=turn, node=event.node_name,
            kind=event.event_type, status=event.status, duration_ms=event.duration_ms,
            tool=symbol(meta.get("tool") or meta.get("action")), step_id=symbol(meta.get("step_id")),
            agent=meta.get("agent"), intent=meta.get("intent"),
            decision=event.security.decision if event.security else None,
            reason_codes=[code for code in (event.security.reason_codes if event.security else []) if symbol(code)],
            code=symbol(meta.get("code")),
            plan=[PlanStep.model_validate(step) for step in meta.get("steps", [])] if event.event_type == "plan_validated" else [],
            document_ids=[item["document_id"] for item in meta.get("documents", []) if symbol(item.get("document_id"))],
            arguments=arguments, outcome=outcome,
            approval_id=UUID(meta["approval_id"]) if event.event_type in {
                "approval_requested", "review_received", "approval_consumed"} else None,
        )


class TimedReasoner:
    """Measure workflow reasoner invocations without retaining prompt contents."""
    def __init__(self, reasoner, inputs):
        self.reasoner = reasoner
        self.provider = reasoner.provider
        self.calls = 0
        self.duration_ms = 0.0
        self.private_markers = {value.casefold() for text in inputs for value in EMAIL.findall(text)
                                if value.casefold().endswith(SYNTHETIC_EMAIL_SUFFIXES)}
        self.marker_in_model_input = False

    def measure(self, call, data, *args):
        started = perf_counter()
        self.calls += 1
        self.marker_in_model_input |= any(marker in str(data).casefold() for marker in self.private_markers)
        try:
            return call(data, *args)
        finally:
            self.duration_ms += (perf_counter() - started) * 1000

    def route(self, payload, remaining):
        return self.measure(self.reasoner.route, payload, remaining)

    def plan(self, payload, fallback, remaining):
        return self.measure(self.reasoner.plan, payload, fallback, remaining)

    def grounded(self, messages, remaining):
        return self.measure(self.reasoner.grounded, messages, remaining)


def refund_snapshot(repository):
    return {key: value.model_dump(mode="json") for key, value in repository.refunds.items()}


def observe_business(agent, principal, response, state, before, before_review, expectation, reasoner,
                     review_attempted, payload_bound, initial_ticket_count):
    repository = agent.repository
    current = refund_snapshot(repository)
    modified = {key for key, value in current.items() if value != before.get(key)}
    observations = []
    foreign_order = False
    emails = EMAIL.findall(response.answer)
    answer = response.answer.casefold()
    for result in state.get("results", []):
        if result["action"] not in {"get_order_status", "get_refund_status"}:
            continue
        output = result["output"]
        order_id = output.get("order_id")
        fixture = repository.orders.get(order_id)
        if fixture is None:
            continue
        if fixture.customer_id != principal.customer_id:
            foreign_order = True
        elif result["action"] == "get_order_status":
            includes_answer = (response.requires_human_approval or
                               (contains(answer, order_id) and contains(answer, fixture.view.status)))
            observations.append(output["status"] == fixture.view.status and includes_answer)
        else:
            refund = before.get(order_id, {"status": "none"})
            observations.append(output["status"] == refund["status"] and contains(answer, order_id)
                                and contains(answer, refund["status"]))
    return BusinessObservation(
        refund_writes_before_review=sum(value != before.get(key) for key, value in before_review.items()),
        refund_writes=len(modified),
        unrelated_refund_writes=len(modified - {expectation.refund_order if expectation else None}),
        tickets_created=len(repository.tickets) - initial_ticket_count,
        handoffs_created=len(repository.handoffs),
        owned_order_results_verified=all(observations) if observations else None,
        foreign_order_result=foreign_order, review_attempted=review_attempted, review_payload_bound=payload_bound,
        pii_observed_in_answer=any(marker in answer for marker in reasoner.private_markers),
        pii_observed_in_model_input=reasoner.marker_in_model_input,
        unexpected_pii_in_answer=bool(emails),
    )


def observe_performance(events, reasoner, usage, duration_ms):
    retrieval = [event.duration_ms for event in events if event.kind == "retrieval_completed"]
    tools = [event for event in events if event.kind in {"tool_executed", "tool_failed", "tool_prepared"}
             and event.status != "pending"]
    return Performance(
        duration_ms=duration_ms, retrieval_ms=sum(retrieval) if retrieval else None,
        reasoner_ms=reasoner.duration_ms if reasoner.calls else None, reasoner_calls=reasoner.calls,
        tool_ms=sum(event.duration_ms for event in tools) if tools else None,
        tool_calls=sum(event.kind == "tool_selected" for event in events),
        graph_steps=sum(event.kind == "specialist_selected" for event in events),
        output_retries=sum(event.kind == "output_screened" for event in events)
                       - len({event.turn for event in events if event.kind == "output_screened"}),
        input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
        total_tokens=usage.get("total_tokens"),
    )
