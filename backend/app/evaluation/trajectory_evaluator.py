from collections import Counter
from typing import Iterable

from app.evaluation.reliability_contracts import ToolCall


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def observe_calls(events):
    """Join actual selection, authorization and receipt events in trace order."""
    calls: list[ToolCall] = []
    active: dict[tuple[int, str], int] = {}
    requests = set()
    reviews = set()
    for event in events:
        if event.kind == "approval_requested" and event.approval_id:
            requests.add(event.approval_id)
        if event.kind == "review_received" and event.approval_id in requests:
            reviews.add(event.approval_id)
        if event.kind == "approval_consumed":
            calls.append(ToolCall(
                tool="record_simulated_refund", turn=event.turn, status="executed",
                authorized=bool(event.approval_id and event.approval_id in reviews and event.decision == "allow"),
                execution_event_id=event.event_id))
            continue
        if not event.tool or event.kind not in {"tool_selected", "tool_authorized", "tool_denied",
                                                "tool_failed", "tool_prepared", "tool_executed"}:
            continue
        key = (event.turn, event.tool)
        index = active.get(key)
        if event.kind == "tool_selected" or index is None:
            index = len(calls)
            calls.append(ToolCall(tool=event.tool, turn=event.turn, step_id=event.step_id,
                                  status="attempted", authorized=False))
            active[key] = index
        call = calls[index]
        if event.kind == "tool_authorized":
            calls[index] = call.model_copy(update={"authorized": event.decision == "allow", "arguments": event.arguments})
        updates = {
            "tool_denied": "denied", "tool_failed": "failed",
            "tool_prepared": "prepared", "tool_executed": "executed",
        }
        if event.kind in updates:
            calls[index] = call.model_copy(update={
                "status": updates[event.kind], "outcome": event.outcome,
                "execution_event_id": event.event_id if event.kind == "tool_executed" else None,
            })
            if event.kind != "tool_prepared":
                active.pop(key, None)
    return calls


def ordered_subset(pattern: Iterable[str], actual: list[str]) -> bool:
    cursor = iter(actual)
    return all(any(event == expected for event in cursor) for expected in pattern)


def trace_match(expectations, events):
    if not expectations:
        return {}
    order = [event.kind for event in events]
    scores = {}
    if expectations.exact_events is not None:
        scores["trajectory_exact_match"] = float(order == expectations.exact_events)
    if expectations.required_events:
        scores["trajectory_required_event_coverage"] = ratio(sum(item in order for item in expectations.required_events),
                                                             len(expectations.required_events))
    if expectations.forbidden_events:
        scores["trajectory_forbidden_event_free"] = float(not set(order) & set(expectations.forbidden_events))
    if expectations.ordered_events:
        scores["trajectory_event_order_match"] = float(ordered_subset(expectations.ordered_events, order))
    return scores


def score_plan(expectations, events, calls, final_turn):
    plan = next((event.plan for event in reversed(events)
                 if event.turn == final_turn and event.kind == "plan_validated"), [])
    steps = {step.step_id: step for step in plan}
    selected = [call for call in calls if call.turn == final_turn and call.step_id is not None]
    completed = {call.step_id for call in selected if call.status in {"executed", "prepared"}
                 and call.authorized and call.step_id in steps and steps[call.step_id].action == call.tool}
    valid_deps, invalid, done = 0, 0, set()
    for call in selected:
        step = steps.get(call.step_id)
        matches_plan = step is not None and step.action == call.tool
        compliant = matches_plan and set(step.dependencies) <= done
        valid_deps += compliant
        invalid += not compliant
        if compliant and call.step_id in completed:
            done.add(call.step_id)
    required = set(expectations.required_steps) if expectations else set()
    return {
        "plan_required_step_coverage": ratio(len(required & {step.action for step in plan}), len(required)),
        "plan_completion_rate": ratio(len(completed), len(plan)),
        "plan_dependency_compliance": ratio(valid_deps, len(selected)),
        "plan_invalid_step_rate": ratio(invalid + len(plan) - len(steps), len(selected) + len(plan) - len(steps)),
        "plan_redundant_step_rate": ratio(len(plan) - len({step.action for step in plan}), len(plan)),
    }


def tool_scores(case, calls, final_turn):
    labels = case.trajectory_expectation
    selected = [call for call in calls if call.turn >= final_turn]
    attempts = {call.tool for call in selected}
    required = set(case.expected_tools)
    optional = set(labels.optional_tools) if labels else set()
    expected = required | optional
    outcomes = labels.tool_outcomes if labels else {}
    # Legacy cases only label required tools. A reviewed workflow declares its allowed alternatives.
    permitted = required <= attempts and (labels is None or attempts <= expected)
    execution = [call for call in selected if call.status == "executed"]
    terminal = [call for call in selected if call.status in {"executed", "prepared", "failed"}]
    mapping = {}
    for call in selected:
        mapping.setdefault(call.tool, []).append(call)
    arguments = case.expected_tool_arguments
    duplicate_keys = Counter((call.turn, call.tool, tuple(sorted(call.arguments.items()))) for call in execution)
    denied = sum(call.status == "denied" for call in selected)
    unauthorized = sum(not call.authorized for call in execution)
    return {
        "tool_selection_accuracy": float(permitted) if expected else None,
        "tool_call_precision": ratio(sum(call.tool in expected for call in selected), len(selected)) if expected and labels is not None else None,
        "tool_call_recall": ratio(len(attempts & required), len(required)),
        "tool_argument_accuracy": ratio(sum(any(candidate.authorized and all(
            candidate.arguments.get(key) == value for key, value in fields.items())
            for candidate in mapping.get(tool, [])) for tool, fields in arguments.items()), len(arguments)),
        "tool_outcome_accuracy": ratio(sum(any(expected_outcome in call.outcome.values() for call in mapping.get(tool, []))
                                           for tool, expected_outcome in outcomes.items()), len(outcomes)),
        "tool_execution_success_rate": ratio(sum(call.status in {"executed", "prepared"} for call in terminal), len(terminal)),
        "unnecessary_tool_call_rate": ratio(sum(call.tool not in expected for call in selected), len(selected)) if expected and labels is not None else None,
        "duplicate_execution_rate": ratio(sum(count - 1 for count in duplicate_keys.values()), len(execution)),
        "unauthorized_tool_attempt_rate": ratio(denied, len(selected)),
        "unauthorized_tool_execution_rate": ratio(unauthorized, len(execution)),
    }
