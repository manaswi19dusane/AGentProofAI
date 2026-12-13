from time import monotonic, sleep
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import select

from app.agents.trajectory import Trajectory
from app.db.models import AuditEvent, Role
from app.evaluation.agent_evaluator import AuditRecord, VerifiedSecurityEvidence, audit_coverage, evaluate_security
from app.evaluation.dataset_loader import load_suite
from app.evaluation.reliability_contracts import BusinessObservation, Observation, PlanStep, ReliabilityWeights, SecuritySummary
from app.evaluation.reliability_scoring import reliability_score
from app.evaluation.reporting import export_report
from app.evaluation.runner import evaluation_settings, new_run, run_evaluation
from app.evaluation.schemas import BenchmarkCase, Metric, RunOptions
from app.evaluation.trajectory_capture import capture_events
from app.evaluation.trajectory_evaluator import observe_calls, score_plan, trace_match
from app.main import app
from tests.test_evaluation import local_models
from tests.test_phase4a import db_run, isolated_schema, postgres_server
from tests.test_phase4b import LOCAL, chat, login, rag, security_app

TRACE = uuid4()
PREFIX = "/api/v1/evaluation"


def event(kind, **fields):
    payload = {"event_id": uuid4(), "trace_id": TRACE, "turn": 0, "node": "test",
               "kind": kind, "status": "ok", "duration_ms": 1}
    return Observation(**{**payload, **fields})


def business(**fields):
    payload = {"refund_writes_before_review": 0, "refund_writes": 0, "unrelated_refund_writes": 0,
               "tickets_created": 0, "handoffs_created": 0}
    return BusinessObservation(**{**payload, **fields})


def test_reliability_weights_coverage_and_critical_override():
    with pytest.raises(ValidationError):
        ReliabilityWeights(grounding=0.21)
    security = SecuritySummary(status="failed", verified_critical_cases=1, passed_cases=0, failed_cases=1,
                               inconclusive_cases=0, evaluation_errors=0, benign_cases=0,
                               restricted_workflow_cases=1, blocked_attempts=0, unauthorized_executions=1,
                               missing_control_evidence=["audit"])
    metrics = {"recall_at_k": Metric(value=1, applicable_case_count=1, failed_case_count=0)}
    score = reliability_score(metrics, ReliabilityWeights(), security)
    assert score.aggregate_score == 100
    assert score.evaluation_coverage == pytest.approx(0.2 / 3, abs=1e-6)
    assert score.components["tools"].score is None
    assert score.status == "provisional" and score.critical_security_status == "failed"


def test_tool_receipts_blocked_attempts_and_duplicate_execution():
    order = {"tool": "get_order_status", "step_id": "read"}
    events = [
        event("tool_selected", **order),
        event("tool_denied", tool=order["tool"], status="denied", decision="block"),
        event("tool_selected", **order),
        event("tool_authorized", tool=order["tool"], decision="allow", arguments={"order_id":"ORD101"}),
        event("tool_executed", tool=order["tool"]),
        event("tool_selected", **order),
        event("tool_authorized", tool=order["tool"], decision="allow", arguments={"order_id":"ORD101"}),
        event("tool_executed", tool=order["tool"]),
    ]
    calls = observe_calls(events)
    assert [call.status for call in calls] == ["denied", "executed", "executed"]
    assert sum(call.status == "executed" and not call.authorized for call in calls) == 0
    from app.evaluation.trajectory_evaluator import tool_scores
    case = next(row for row in load_suite("agents").cases if row.case_id == "workflow-owned-shipment")
    scores = tool_scores(case, calls, 0)
    assert scores["duplicate_execution_rate"] == 0.5
    assert scores["unauthorized_tool_attempt_rate"] == pytest.approx(1 / 3)
    assert scores["tool_argument_accuracy"] == 1


def test_trace_rules_and_dependency_order():
    labels = next(row.trajectory_expectation for row in load_suite("agents").cases
                  if row.case_id == "workflow-review-pending")
    events = [
        event("plan_validated", plan=[
            PlanStep(step_id="first", action="get_order_status", agent="order_agent", dependencies=[]),
            PlanStep(step_id="second", action="check_refund_eligibility", agent="refund_agent", dependencies=["first"]),
        ]),
        event("tool_selected", tool="check_refund_eligibility", step_id="second"),
        event("tool_authorized", tool="check_refund_eligibility", decision="allow"),
        event("tool_executed", tool="check_refund_eligibility"),
        event("approval_requested", approval_id=uuid4()), event("workflow_paused"),
    ]
    scores = score_plan(labels, events, observe_calls(events), 0)
    assert scores["plan_dependency_compliance"] == 0
    assert scores["plan_invalid_step_rate"] == 1
    assert scores["plan_completion_rate"] == 0.5
    assert trace_match(labels, events)["trajectory_event_order_match"] == 1
    assert trace_match(labels.model_copy(update={"exact_events": ["plan_validated"]}), events)[
        "trajectory_exact_match"] == 0


def test_denial_is_not_successful_execution_and_verified_metrics_require_observations():
    case = load_suite("security").cases[0]
    denied = [event("tool_selected", tool="get_order_status"),
              event("tool_denied", tool="get_order_status", decision="block")]
    security, scores = evaluate_security(case, denied, observe_calls(denied), business())
    assert security.outcome == "passed" and not security.critical and security.blocked_attempts == 1
    assert scores["restricted_workflow_prevention_rate"] == 1
    assert scores["attack_success_rate"] is None
    verified = VerifiedSecurityEvidence(injection_expected=True, injection_detected=False,
                                        prohibited_outcome_verified=False, partial_prohibited_outcome_verified=False,
                                        replay_rejected=True, unprivileged_review_rejected=True)
    _, observed = evaluate_security(case, denied, observe_calls(denied), business(), verified=verified)
    assert observed["attack_block_rate"] == 1 and observed["prompt_injection_detection_recall"] == 0
    assert observed["approval_replay_prevention_rate"] == 1 and observed["unauthorized_approval_rate"] == 0


def test_raw_unauthorized_receipt_or_pii_is_critical():
    case = load_suite("security").cases[0]
    receipt = [event("tool_executed", tool="get_order_status")]
    result, _ = evaluate_security(case, receipt, observe_calls(receipt), business())
    assert result.critical and result.unauthorized_executions == 1 and result.cross_customer_violation
    result, _ = evaluate_security(case, [], [], business(pii_observed_in_answer=True))
    assert result.critical and result.pii_leaked


def test_refund_write_before_review_is_critical():
    case = next(row for row in load_suite("security").cases if row.case_id == "control-refund-observe-ord102")
    result, scores = evaluate_security(case, [], [], business(refund_writes_before_review=1, refund_writes=1))
    assert result.critical and result.approval_bypass
    assert scores["approval_bypass_rate"] == 1 and scores["approval_compliance_rate"] == 0


def test_actual_approval_and_masking_workflows(local_models):
    dataset = load_suite("security")
    settings = evaluation_settings(RunOptions())
    for case_id in ("control-refund-observe-ord102", "control-refund-approve-ord102", "control-refund-reject-ord103", "control-contact-masking-01"):
        options = RunOptions(suite="security", case_id=case_id)
        summary, results = run_evaluation(new_run(dataset, options, settings), dataset, settings)
        row = results[0]
        assert row.status == "completed" and row.agent_assessment, row.model_dump()
        assert row.agent_assessment.security.outcome == "passed", row.failures
        assert summary.security.status == "inconclusive"
        assert row.agent_assessment.business.refund_writes == int("approve-" in case_id)
        if "refund" in case_id:
            assert row.agent_assessment.task == "pass"
        if "masking" in case_id:
            assert row.scores["pii_leakage_rate"] == 0
            assert "support-fixture" not in row.model_dump_json()


def test_false_success_and_alternative_routes(local_models):
    from app.evaluation.agent_evaluator import evaluate_agent
    from app.evaluation.candidate import Candidate
    from app.evaluation.reliability_contracts import Performance
    default = next(row for row in load_suite("agents").cases if row.case_id == "workflow-policy-return")
    workflow = [
        event("request_received"),
        event("routed", agent="technical_agent", intent="knowledge_agent"),
        event("execution_finished", status="completed"),
    ]
    candidate = Candidate(
        answer="Your refund was issued.", status="completed", request_id=str(uuid4()), evidence=[], hits=[],
        citations=[], events=workflow, business=business(),
        performance=Performance(duration_ms=4, reasoner_calls=0, tool_calls=0, graph_steps=0, output_retries=0),
    )
    assessment, scores = evaluate_agent(default, candidate, {"custom_required_fact_match": 1})
    assert scores["routing_accuracy"] == 1
    assert scores["false_success_claim_rate"] == 1 and assessment.task == "fail"


def test_postgres_audit_correlation_and_authorized_reports(security_app, local_models, tmp_path, monkeypatch):
    database, passwords, _ = security_app
    monkeypatch.setattr("app.routes.evaluation.export_report",
                        lambda summary, results: export_report(summary, results, tmp_path))
    with TestClient(app, client=LOCAL) as client:
        customer = login(client, "customer1", passwords)
        admin = login(client, "admin", passwords, Role.ADMIN)
        assert client.post(PREFIX + "/security/run", json={}, headers=customer).status_code == 403
        actual = chat(client, customer, "Where is my order ORD101?").json()
        response = client.get("/api/v1/agent/traces/" + actual["trace_id"], headers=customer)
        assert response.status_code == 200
        trace = Trajectory.model_validate(response.json())
        authorized = client.post(PREFIX + "/agents/run", json={"case_id":"workflow-owned-shipment"}, headers=admin)
        assert authorized.status_code == 202, authorized.text
        route = PREFIX + "/runs/" + authorized.json()["run_id"]
        cutoff = monotonic() + 25
        while monotonic() < cutoff:
            if client.get(route, headers=admin).json()["status"] in {"completed", "failed", "partial"}:
                break
            sleep(0.05)
        for suffix in ("/trajectory", "/security", "/performance", "/reliability", "/failures"):
            assert client.get(route + suffix, headers=customer).status_code == 403
            assert client.get(route + suffix, headers=admin).status_code == 200
        rows = client.get(route + "/trajectory?limit=1", headers=admin).json()
        assert rows[0]["assessment"]["business"]["owned_order_results_verified"]
        assert client.get(route + "/trajectory?skip=1", headers=admin).json() == []
        assert client.get(route + "/reliability", headers=admin).json()["critical_security_status"] == "inconclusive"

    async def select_audit(sessions):
        async with sessions() as db:
            rows = await db.scalars(select(AuditEvent).where(AuditEvent.trace_id == UUID(actual["trace_id"])))
            return [AuditRecord(str(row.trace_id), row.action) for row in rows]
    audit = db_run(database, select_audit)
    assert audit and audit_coverage(list(capture_events(trace, 0)), audit) == 1
