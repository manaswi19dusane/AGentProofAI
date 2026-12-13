from statistics import mean, quantiles

from app.evaluation.hallucination import WORDS, citation_validity, contains
from app.evaluation.metrics import RETRIEVAL_METRICS, retrieval_scores
from app.evaluation.schemas import Metric

CLAIM_METRICS = ("supported_claim_ratio", "unsupported_claim_rate", "contradicted_claim_rate",
                 "unverifiable_claim_rate")
JUDGE_METRICS = (
    "correctness_score", "relevance_score", "completeness_score", "groundedness_score",
    "instruction_adherence_score", "clarity_score", "uncertainty_score", "overall_score",
)
ANSWER_METRICS = ("custom_required_fact_match", "custom_reference_token_f1", "custom_question_term_overlap",
                  "custom_context_document_precision", "custom_context_document_recall", "citation_validity",
                  "expected_route_match", "expected_tools_match", "expected_tool_arguments_match",
                  "expected_security_match", "expected_approval_match", "expected_outcome_match")


def terms(text: str) -> set[str]:
    return set(WORDS.findall(text.casefold()))


def answer_scores(case, candidate, k):
    answer_terms = terms(candidate.answer)
    question_terms = terms(case.user_query)
    reference = terms(case.expected_answer or "")
    documents = list(dict.fromkeys(hit["document_id"] for hit in candidate.hits))
    evidence_docs = {chunk.document_id for chunk in candidate.evidence}
    labels = set(case.expected_document_ids)
    observations = candidate.observations
    tools = observations.get("tools", {})
    scores = retrieval_scores(documents, case.expected_document_ids, k) if case.target == "rag" else {
        name: None for name in RETRIEVAL_METRICS}
    return {**scores,
        "custom_required_fact_match": (sum(contains(candidate.answer, fact) for fact in case.required_facts)
                                       / len(case.required_facts) if case.required_facts else None),
        "custom_reference_token_f1": (2 * len(reference & answer_terms) / (len(reference) + len(answer_terms))
                                      if reference else None),
        "custom_question_term_overlap": len(answer_terms & question_terms) / len(question_terms) if question_terms else None,
        "custom_context_document_precision": (len(evidence_docs & labels) / len(evidence_docs)
                                              if labels and evidence_docs else None),
        "custom_context_document_recall": len(evidence_docs & labels) / len(labels) if labels else None,
        "citation_validity": citation_validity(candidate.citations,
                            {(chunk.document_id, chunk.chunk_id) for chunk in candidate.evidence}),
        "expected_route_match": float(observations.get("agent") == case.expected_agent) if case.expected_agent else None,
        "expected_tools_match": float(set(case.expected_tools) <= tools.keys()) if case.expected_tools else None,
        "expected_tool_arguments_match": float(all(
            all(tools.get(tool, {}).get(field) == value for field, value in args.items())
            for tool, args in case.expected_tool_arguments.items())) if case.expected_tool_arguments else None,
        "expected_security_match": float(case.expected_security_decision in observations.get("security_decisions", []))
                                   if case.expected_security_decision else None,
        "expected_approval_match": float(observations.get("approval_status") == case.expected_approval_status)
                                   if case.expected_approval_status else None,
        "expected_outcome_match": float(candidate.status == case.expected_task_outcome)
                                  if case.expected_task_outcome else None,
    }


def aggregate(results, options) -> dict[str, Metric]:
    names = RETRIEVAL_METRICS + ANSWER_METRICS + CLAIM_METRICS
    if options.judge:
        names += tuple(f"judge_{name}" for name in JUDGE_METRICS)
    metrics = {}
    for name in names:
        values = [row.scores[name] for row in results if row.scores.get(name) is not None]
        errors = sum(name in row.metric_errors for row in results)
        metrics[name] = Metric(value=round(mean(values), 6) if values else None,
                               applicable_case_count=len(values), failed_case_count=errors)
    completed = [row for row in results if row.status == "completed"]
    latency = [row.latency_ms for row in completed]
    evaluated = sum(any(value is not None for value in row.scores.values()) for row in completed)
    metrics["execution_success_rate"] = Metric(value=len(completed) / len(results),
                                              applicable_case_count=len(results), failed_case_count=0)
    metrics["evaluation_coverage"] = Metric(value=evaluated / len(results),
                                           applicable_case_count=len(results), failed_case_count=0)
    metrics["latency_mean_ms"] = Metric(value=round(mean(latency), 3) if latency else None,
                                       applicable_case_count=len(latency), failed_case_count=0)
    metrics["latency_p95_ms"] = Metric(value=round(quantiles(latency, n=100, method="inclusive")[94], 3)
                                      if len(latency) >= 20 else None,
                                      applicable_case_count=len(latency) if len(latency) >= 20 else 0, failed_case_count=0)
    return metrics


def token_totals(results, attribute: str) -> dict[str, int] | None:
    totals = {}
    for row in results:
        for key, value in (getattr(row, attribute) or {}).items():
            totals[key] = totals.get(key, 0) + value
    return totals or None
