from collections import defaultdict

from app.evaluation.agent_evaluator import classify_failures
from app.evaluation.reliability_contracts import Failure
from app.evolution.configuration_registry import digest
from app.evolution.schemas import Evidence, Finding

TOOL_CATEGORIES = {"incorrect_tool_selection", "incorrect_tool_arguments", "tool_execution_failure",
                   "authorization_failure", "duplicate_execution"}
SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2}


def failure_evidence(row, failure):
    assessment = row.agent_assessment
    tools = set()
    if assessment and failure.category in TOOL_CATEGORIES:
        event_ids = set(failure.event_ids)
        tools = {event.tool for event in assessment.events if event.event_id in event_ids and event.tool}
        if failure.category == "tool_execution_failure":
            tools = {call.tool for call in assessment.tool_calls if call.status == "failed"} or tools
    # Ambiguous attribution stays unknown, even if several tools appear in the trace.
    tool = next(iter(tools)) if len(tools) == 1 else None
    return assessment.actual_route if assessment else None, tool


def analyze_failures(source, version: str, token_budget: int | None) -> list[Finding]:
    groups = defaultdict(dict)
    for row in source.cases:
        failures = list(row.failures)
        categories = {failure.category for failure in failures}
        # Older benchmark exports can have scores and traces but no classified failures.
        inferred = classify_failures(row.case_id, row.scores, row.agent_assessment,
                                     row.trace_id, row.error_code)
        failures.extend(failure for failure in inferred if failure.category not in categories)
        categories.update(failure.category for failure in inferred)
        checks = {
            "retrieval_failure": ("grounding", "Recall below one on a scored retrieval case.",
                                  row.scores.get("recall_at_k") is not None and row.scores["recall_at_k"] < 1),
            "missing_context": ("grounding", "Context recall below one on a scored case.",
                                row.scores.get("custom_context_document_recall") is not None
                                and row.scores["custom_context_document_recall"] < 1),
            "latency_failure": ("performance", "Elapsed time exceeded the recorded run target.",
                                row.latency_ms > source.summary.run.options.performance_target_ms),
            "evaluation_error": ("task", "Case execution failed or a metric returned an error.",
                                 row.status == "failed" or bool(row.metric_errors)),
        }
        usage = row.token_usage or {}
        scores = {key: row.scores[key] for key in (
            "recall_at_k", "custom_context_document_recall", "expected_outcome_match", "custom_required_fact_match",
            "routing_accuracy", "tool_argument_accuracy", "citation_validity", "unsupported_claim_rate")
            if row.scores.get(key) is not None}
        scores["latency_ms"] = row.latency_ms
        if row.agent_assessment:
            performance = row.agent_assessment.performance
            for key in ("retrieval_ms", "reasoner_ms", "tool_ms", "reasoner_calls", "tool_calls",
                        "graph_steps", "output_retries"):
                value = getattr(performance, key)
                if value is not None:
                    scores[key] = value
        tokens = usage.get("total_tokens")
        if tokens is not None:
            scores["total_tokens"] = tokens
        if token_budget is not None and tokens is not None and tokens > token_budget:
            key = ("performance", "token_budget_exceeded", "medium",
                   row.agent_assessment.actual_route if row.agent_assessment else None, None)
            groups[key][row.case_id] = ("Observed token usage exceeded the supplied budget.",
                                        Evidence(case_id=row.case_id, target=row.target, trace_id=row.trace_id,
                                                 signals=scores))
        for category, (component, observation, observed) in checks.items():
            if observed and category not in categories:
                failures.append(Failure(case_id=row.case_id, category=category, severity="medium", component=component,
                                        trace_id=row.trace_id, expected="", actual=observation, recommendation=""))
        for failure in failures:
            agent, tool = failure_evidence(row, failure)
            key = (failure.component, failure.category, failure.severity, agent, tool)
            existing = groups[key].get(row.case_id)
            event_ids = set(failure.event_ids)
            if existing:
                event_ids.update(existing[1].event_ids)
            # Use typed evidence only. Free-form case answers and failure messages are never exported.
            groups[key][row.case_id] = (failure.category.replace("_", " ").capitalize(),
                                        Evidence(case_id=row.case_id, target=row.target,
                                                 trace_id=failure.trace_id or row.trace_id,
                                                 event_ids=sorted(event_ids), signals=scores))
    findings = []
    for key, occurrences in groups.items():
        component, category, severity, agent, tool = key
        evidence = [occurrences[case_id][1] for case_id in sorted(occurrences)]
        count = len(evidence)
        finding_id = digest([str(source.summary.run.run_id), key, version])
        findings.append(Finding(finding_id=finding_id, component=component, category=category,
                                severity=severity, agent=agent, tool=tool, configuration_version=version,
                                occurrences=count, affected_cases=count, frequency_over_run=count / len(source.cases),
                                observation=occurrences[evidence[0].case_id][0], evidence=evidence))
    return sorted(findings, key=lambda f: (SEVERITY_ORDER[f.severity], -f.affected_cases, f.category, f.finding_id))
