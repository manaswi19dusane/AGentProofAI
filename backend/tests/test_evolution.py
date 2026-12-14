from datetime import datetime, timezone
from uuid import uuid4

import pytest

from app.evaluation.reliability_contracts import Failure
from app.evaluation.reporting import export_report
from app.evaluation.schemas import CaseResult, DatasetInfo, Metric, RunInfo, RunOptions, RunSummary
from app.evolution.evolution_advisor import advise
from app.evolution.reporting import export_evolution
from app.evolution.repositories import EvaluationEvidence, load_report
from app.evolution.schemas import AnalysisOptions
from app.rag.config import Settings
from app.evolution.configuration_registry import capture_rag_settings


def case(case_id, **updates):
    defaults = dict(case_id=case_id, category="technical", target="rag", status="completed", latency_ms=150)
    return CaseResult(**(defaults | updates))


def source_for(*cases, rag_parameters=None):
    failed = sum(row.status == "failed" for row in cases)
    started_at = datetime.now(timezone.utc)
    summary = RunSummary(
        run=RunInfo(
            run_id=uuid4(), dataset=DatasetInfo(name="test", version="v1", description="Fixture benchmark",
                                              case_count=len(cases), fingerprint="example", label_status="reviewed"),
            options=RunOptions(), model_name="synthetic-mock", judge_model=None,
            embedding_model="example", reranker_model="example", prompt_version=None,
            rag_parameters=rag_parameters, status="completed" if not failed else "partial",
            started_at=started_at, completed_at=started_at,
        ),
        case_count=len(cases), completed_cases=len(cases) - failed, failed_cases=failed,
        metrics={"recall_at_k": Metric(value=0.5, applicable_case_count=1, failed_case_count=1),
                 "judge_overall_score": Metric(value=None, applicable_case_count=0, failed_case_count=1),
                 "ragas_faithfulness": Metric(value=None, applicable_case_count=0, failed_case_count=0)},
    )
    return EvaluationEvidence(summary, tuple(cases))


def test_report_round_trip_and_repeatable_candidate_registry(tmp_path):
    rows = [
        case("policy-a", scores={"recall_at_k": 0.5}, answer="internal text to omit", trace_id=uuid4()),
        case("policy-b", scores={"recall_at_k": 0.75, "custom_context_document_recall": 0.5}),
        case("policy-c", scores={"recall_at_k": 1, "custom_required_fact_match": 0}),
        case("failed", status="failed", error_code="provider_timeout"),
    ]
    source = source_for(*rows, rag_parameters=capture_rag_settings(Settings()))
    phase5_path = export_report(source.summary, rows, tmp_path / "evaluation")
    from_disk = load_report(phase5_path)
    options = AnalysisOptions()
    report = advise(from_disk, options)
    assert report == advise(source, options)
    retrieval = next(finding for finding in report.findings if finding.category == "retrieval_failure")
    assert retrieval.affected_cases == 2 and retrieval.frequency_over_run == 0.5
    assert retrieval.evidence[0].trace_id == rows[0].trace_id
    assert "internal text to omit" not in report.model_dump_json()
    assert report.metrics["recall_at_k"].state == "partial"
    assert report.metrics["judge_overall_score"].state == "failed"
    assert report.metrics["ragas_faithfulness"].state == "missing"
    assert {(change.key, change.previous, change.proposed)
            for item in report.candidates for change in item.changes} == {
                ("run_options.top_k", 4, 6), ("rag.max_context_tokens", 6000, 6512)}
    output = export_evolution(report, tmp_path / "evolution")
    assert output == export_evolution(report, tmp_path / "evolution")
    assert len(list((output / "candidates").glob("*.json"))) == len(report.candidates)


def test_legacy_context_does_not_assume_settings_and_token_budget_is_explicit():
    source = source_for(case("policy-a", scores={"custom_context_document_recall": 0.5},
                             token_usage={"total_tokens": 201}))
    default = advise(source, AnalysisOptions())
    assert [finding.category for finding in default.findings] == ["missing_context"]
    assert not default.candidates
    budget = advise(source, AnalysisOptions(token_budget=200))
    assert {finding.category for finding in budget.findings} == {"missing_context", "token_budget_exceeded"}
    assert budget.analysis_id != default.analysis_id


def test_mismatched_case_counts_cannot_yield_proposals():
    source = source_for(case("policy-a"))
    with pytest.raises(ValueError, match="reconcile"):
        EvaluationEvidence(source.summary, ())


def test_critical_security_evidence_requires_review_without_config_changes():
    trace_id = uuid4()
    source = source_for(case("approval", target="agent", failures=[
        Failure(case_id="approval", category="approval_failure", severity="critical", component="security",
                trace_id=trace_id, expected="approval", actual="internal evidence", recommendation="review"),
    ]))
    report = advise(source, AnalysisOptions())
    assert report.recommendations[0].priority == "urgent_review"
    assert report.findings[0].evidence[0].trace_id == trace_id
    assert not report.candidates
