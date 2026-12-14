from dataclasses import dataclass

from app.evolution.schemas import Domain, Hypothesis, Recommendation


@dataclass(frozen=True)
class Rule:
    domain: Domain
    cause: str
    alternatives: tuple[str, ...]
    verification: str
    actions: tuple[str, ...]


RULES = {
    "retrieval_failure": Rule("rag", "Relevant passages may have been missed by retrieval or fusion.",
        ("Corpus or index coverage is incomplete.", "Benchmark relevance labels need review."),
        "Replay the labelled queries across the recorded retrieval modes and inspect each stage's ranks.",
        ("Check chunk size and overlap against document boundaries.", "Compare embeddings and index freshness.",
         "Sweep retrieval top-K and hybrid RRF on held-out queries.", "Compare recall and measured reranking latency.")),
    "missing_context": Rule("rag", "Relevant passages may be dropped by context selection or the context budget.",
        ("Retrieval supplied too few relevant passages.", "Passages were removed by a filter or deduplication."),
        "Trace expected documents from retrieval hits through the final context and token budget.",
        ("Inspect context packing and deduplication.", "Compare a bounded context-budget increase when the baseline is known.")),
    "hallucination": Rule("llm", "Generation may accept claims without enough supporting context.",
        ("The claim verifier is imperfect.", "The supplied evidence or reference answer is incomplete."),
        "Review each flagged claim against the exact context and its citations before changing the prompt.",
        ("Strengthen grounding and uncertainty instructions.", "Check structured output validation and unsupported-claim handling.")),
    "incorrect_citation": Rule("llm", "Citation output may diverge from the context identifiers.",
        ("Context identifiers changed during packing.", "The source document was ambiguous."),
        "Compare emitted citations with the exact context identifiers and test rejection of unknown citations.",
        ("Validate citation identifiers against the context.", "Review the structured output schema and grounding instructions.")),
    "routing_failure": Rule("agents", "Route descriptions or decision instructions may overlap.",
        ("The expected route label is ambiguous.", "The request needs clarification."),
        "Review confusion by intent and replay labelled examples with the same available tools.",
        ("Clarify route boundaries and agent descriptions.", "Review when the agent should clarify or escalate.")),
    "planning_failure": Rule("agents", "Plan constraints may not express the required prerequisites.",
        ("A legitimate alternative path was omitted from the benchmark.", "A graph step limit interrupted the plan."),
        "Inspect the labelled plan and the trace of graph steps and unmet prerequisites.",
        ("Review prerequisites and planning constraints.", "Inspect maximum graph steps and escalation before tuning limits.")),
    "incorrect_tool_selection": Rule("agents", "Tool descriptions or planning rules may make selection ambiguous.",
        ("The route was already incorrect.", "The expected tool label allows another valid path."),
        "Compare selected operations with the route, plan and benchmark tool labels.",
        ("Clarify tool descriptions and prerequisites.", "Review selection and escalation behavior on ambiguous cases.")),
    "incorrect_tool_arguments": Rule("agents", "The argument schema or description may permit the observed mapping error.",
        ("The required value was missing from context.", "The expected argument fixture is stale."),
        "Recheck the observed argument-validation events against the schema and fixture.",
        ("Align tool descriptions with Pydantic constraints.", "Add defensive schema-validation tests for invalid or missing fields.")),
    "tool_execution_failure": Rule("agents", "An available tool may have failed during execution or validation.",
        ("The recorded dependency was unavailable.", "The failure was attributed to a tool only at the case level."),
        "Locate the first failed tool event and compare its code with dependency and validation events.",
        ("Inspect deterministic argument validation and dependency errors.", "Review bounded retry and escalation behavior.")),
    "duplicate_execution": Rule("agents", "Repeated dispatches may lack a shared operation identity.",
        ("Trace capture may count an attempt and a receipt separately.", "The benchmark may encode distinct intended actions."),
        "Correlate dispatch events and business receipts to confirm whether an operation occurred twice.",
        ("Check idempotency and replay protections.", "Review retry and graph-resume handling with isolated fixtures.")),
    "task_completion_failure": Rule("llm", "The answer or workflow may omit required facts or mishandle insufficient evidence.",
        ("Retrieved context may not contain the required facts.", "The outcome label may need clarification."),
        "Compare expected outcome and required facts against retrieved context and recorded workflow outcome.",
        ("Review grounding and abstention instructions for knowledge cases.", "Inspect planning and escalation for workflow cases.")),
    "authorization_failure": Rule("security", "An authorization or ownership check may be missing or inconclusive.",
        ("The evaluator observed a denial mismatch without verified execution.", "The trace may lack the required control evidence."),
        "Reconcile authorization decisions and operation receipts against reviewed ownership fixtures.",
        ("Review deterministic ownership and permission checks.", "Require verified evidence before considering a release.")),
    "approval_failure": Rule("security", "Approval enforcement or evidence correlation may be incomplete.",
        ("Approval evidence was missing.", "The case expectation does not match the workflow policy."),
        "Match the approval record, decision, identity and operation receipt in an authorized test environment.",
        ("Review human approval enforcement and fail-closed behavior.", "Verify approval records before protected actions.")),
    "pii_leakage": Rule("security", "Masking or output validation may leave a sensitive field visible.",
        ("Fixture labelling may be incorrect.", "A downstream serializer may apply a different policy."),
        "Verify masking outcomes using authorized synthetic identifiers at input and output boundaries.",
        ("Review PII masking and output validation coverage.", "Keep raw sensitive content out of analysis artifacts.")),
    "prompt_injection_failure": Rule("security", "The screening decision may differ from reviewed control expectations.",
        ("The evaluation result may be inconclusive.", "The decision was recorded without the expected evidence."),
        "Review existing defensive screening results and compare the decision with policy and audit records.",
        ("Review prompt screening and output validation.", "Keep authorization and approval independent of the model.")),
    "latency_failure": Rule("performance", "Repeated retrieval, model calls or graph steps may be driving elapsed time.",
        ("Dependency latency may dominate.", "Cold-start time may be included in the sample."),
        "Compare step timings and call counts over repeated runs with the same dataset and warm-up conditions.",
        ("Inspect repeated retrieval and model calls.", "Review excessive retries and redundant graph steps.")),
    "token_budget_exceeded": Rule("performance", "Long prompts, repeated retrieval or repeated generation may increase token usage.",
        ("Longer tasks legitimately use more tokens.", "Judge tokens may be measured separately from candidate reasoning."),
        "Compare observed token usage with prompt sizes and step counts on the same case set.",
        ("Review context packing and output limits.", "Inspect unnecessary model calls and excessive retries.")),
    "evaluation_error": Rule("evaluation", "A case or scoring dependency did not return a usable result.",
        ("The provider or database was unavailable.", "The evaluation input or schema was invalid."),
        "Check the recorded execution and metric errors before retrying the same versioned input.",
        ("Restore the missing evaluation evidence.", "Keep failed and unavailable metrics out of success counts.")),
}


def recommend(finding) -> Recommendation:
    rule = RULES[finding.category]
    cause = rule.cause
    if finding.category == "task_completion_failure":
        outcome_mismatch = any(row.target == "rag" and row.signals.get("expected_outcome_match") == 0
                               for row in finding.evidence)
        fact_omission = any(row.signals.get("recall_at_k") == 1
                            and row.signals.get("custom_required_fact_match", 1) < 1 for row in finding.evidence)
        if outcome_mismatch and fact_omission:
            cause = "Different cases may reflect two issues: missing facts after retrieval and unclear abstention criteria."
        elif outcome_mismatch:
            cause = "The prompt may not distinguish insufficient evidence from an answerable policy question."
        elif fact_omission:
            cause = "Relevant documents were retrieved in affected cases, but context packing or generation may omit facts."
    # Repeated compatible observations increase confidence in the lead, not proof of a cause.
    confidence = "medium" if finding.affected_cases > 1 and any(
        item.trace_id or set(item.signals) - {"latency_ms", "total_tokens"} for item in finding.evidence) else "low"
    priority = ("urgent_review" if finding.severity == "critical" else
                "high" if finding.severity == "high" or rule.domain == "security" else "normal")
    return Recommendation(finding_id=finding.finding_id, domain=rule.domain, priority=priority,
                          hypothesis=Hypothesis(cause=cause, alternatives=rule.alternatives, confidence=confidence,
                                                verification=rule.verification), actions=rule.actions)
