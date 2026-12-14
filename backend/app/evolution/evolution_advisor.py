from app.evolution.candidate_generator import generate_candidates
from app.evolution.configuration_registry import configuration_baseline, digest
from app.evolution.failure_analyzer import analyze_failures
from app.evolution.recommendation_engine import recommend
from app.evolution.schemas import AnalysisOptions, EvolutionReport, MetricObservation

OPTIONAL_METRICS = {"ragas_faithfulness", "ragas_answer_relevancy", "judge_overall_score",
                    "recall_at_k", "routing_accuracy", "approval_compliance_rate", "latency_p95_ms",
                    "security_audit_coverage", "prompt_injection_detection_recall", "attack_success_rate"}
SECURITY_MEASURES = {"prompt_injection_detection_recall", "security_audit_coverage", "attack_success_rate",
                     "approval_bypass_rate", "pii_leakage_rate"}


def metric_observations(summary) -> dict[str, MetricObservation]:
    observations = {}
    for name in sorted(summary.metrics.keys() | OPTIONAL_METRICS):
        metric = summary.metrics.get(name)
        if metric is None:
            observations[name] = MetricObservation(value=None, applicable_case_count=0,
                                                   failed_case_count=0, state="missing")
            continue
        if metric.value is None:
            state = ("failed" if metric.failed_case_count else
                     "inconclusive" if summary.security and summary.security.status == "inconclusive"
                     and name in SECURITY_MEASURES else "missing")
        else:
            state = "partial" if metric.failed_case_count else "measured"
        observations[name] = MetricObservation(**metric.model_dump(), state=state)
    return observations


def advise(source, options: AnalysisOptions) -> EvolutionReport:
    summary = source.summary
    version, baseline = configuration_baseline(summary.run)
    findings = analyze_failures(source, version, options.token_budget)
    recommendations = [recommend(finding) for finding in findings]
    candidates = generate_candidates(summary, version, findings, recommendations)
    report = EvolutionReport(
        analysis_id="", run_id=summary.run.run_id, dataset=summary.run.dataset,
        run_status=summary.run.status, configuration_version=version, baseline=baseline,
        case_count=summary.case_count, completed_cases=summary.completed_cases, failed_cases=summary.failed_cases,
        inconclusive_cases=summary.inconclusive_cases,
        security_status=summary.security.status if summary.security else None,
        reliability_score=summary.reliability.aggregate_score if summary.reliability else None,
        reliability_coverage=summary.reliability.evaluation_coverage if summary.reliability else None,
        token_budget=options.token_budget, metrics=metric_observations(summary),
        findings=findings, recommendations=recommendations, candidates=candidates,
    )
    return report.model_copy(update={"analysis_id": digest(report.model_dump(mode="json", exclude={"analysis_id"}))})
