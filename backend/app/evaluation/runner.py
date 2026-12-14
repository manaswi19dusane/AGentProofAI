from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from pydantic import ValidationError

from app.agents.models import AgentError
from app.config import environment
from app.evaluation.agent_evaluator import classify_failures, evaluate_agent
from app.evaluation.reliability_scoring import (AGENT_METRICS, performance_summary, reliability_score,
                                                routing_summary, security_summary)
from app.evaluation.candidate import CandidateExecutor, ExtractiveMock
from app.evaluation.hallucination import assess_claims, claim_scores
from app.evaluation.judge import PROMPT_VERSION, evaluate_judge
from app.evaluation.metrics import RETRIEVAL_METRICS, STRATEGIES, retrieval_observation, retrieval_scores, search_request
from app.evaluation.schemas import CaseResult, Metric, RunInfo, RunSummary
from app.evolution.configuration_registry import capture_rag_settings
from app.evaluation.scoring import CLAIM_METRICS, JUDGE_METRICS, aggregate, answer_scores, token_totals
from app.rag.config import Settings
from app.rag.models import RagError
from app.rag.providers import Gemini
from app.rag.service import RagService
from app.security.pii_detector import mask


def evaluation_settings(options) -> Settings:
    settings = Settings.from_env()
    return settings.model_copy(update={
        "qdrant_url": "", "qdrant_api_key": None,
        "gemini_temperature": 0, "gemini_timeout": min(options.timeout_seconds, settings.gemini_timeout),
        # The enclosing runner controls retries; the provider allows one initial attempt.
        "gemini_retries": 0,
    })


def judge_provider(settings: Settings, judge_model: str) -> Gemini:
    return Gemini(settings.model_copy(update={"gemini_model": judge_model, "gemini_temperature": 0,
                                              "output_tokens": 3500}))


def new_run(dataset, options, settings, judge_model=None) -> RunInfo:
    return RunInfo(
        run_id=uuid4(), dataset=dataset.info, options=options,
        model_name=(settings.gemini_model if options.mode == "gemini" else "synthetic-mock"),
        judge_model=judge_model if options.judge else None,
        application_version=(environment().get("EVALUATION_APPLICATION_VERSION") or "").strip()[:120] or None,
        prompt_version=PROMPT_VERSION if options.judge else None,
        embedding_model=settings.embedding_model, reranker_model=settings.reranker_model,
        rag_parameters=capture_rag_settings(settings),
        status="queued", started_at=datetime.now(timezone.utc),
    )


def safe_error(exc: Exception) -> str:
    if isinstance(exc, (AgentError, RagError)):
        return exc.code
    if isinstance(exc, ValidationError):
        return "invalid_evaluation_output"
    if isinstance(exc, TimeoutError):
        return "evaluation_timeout"
    return "evaluation_failed"


def applicable_metrics(case, options):
    names = set(CLAIM_METRICS)
    names.update({"custom_question_term_overlap", "citation_validity"})
    if case.target == "rag" and case.expected_document_ids:
        names.update(RETRIEVAL_METRICS)
    for label, names_for_label in (
        (case.expected_document_ids, ("custom_context_document_precision", "custom_context_document_recall")),
        (case.expected_answer, ("custom_reference_token_f1",)),
        (case.required_facts, ("custom_required_fact_match",)),
        (case.expected_agent, ("expected_route_match",)),
        (case.expected_tools, ("expected_tools_match",)),
        (case.expected_tool_arguments, ("expected_tool_arguments_match",)),
        (case.expected_security_decision, ("expected_security_match",)),
        (case.expected_approval_status, ("expected_approval_match",)),
        (case.expected_task_outcome, ("expected_outcome_match",)),
    ):
        if label:
            names.update(names_for_label)
    if options.judge:
        names.update(f"judge_{name}" for name in JUDGE_METRICS
                     if case.expected_answer or name not in {"correctness_score", "completeness_score"})
    return names


def evaluate_case(case, executor, options, judge=None) -> CaseResult:
    started = perf_counter()
    base = {"case_id": case.case_id, "category": case.category, "target": case.target}
    for attempt in range(options.retries + 1):
        try:
            candidate = executor.execute(case)
            if perf_counter() - started > options.timeout_seconds:
                raise TimeoutError
            break
        except Exception as exc:
            code = safe_error(exc)
            retryable = code in {"gemini_timeout", "gemini_unavailable", "gemini_rate_limit"}
            if attempt == options.retries or not retryable or perf_counter() - started >= options.timeout_seconds:
                return CaseResult(**base, status="failed", error_code=code,
                                  metric_errors=dict.fromkeys(applicable_metrics(case, options), code),
                                  failures=classify_failures(case.case_id, {}, error=code),
                                  latency_ms=(perf_counter() - started) * 1000)

    scores = answer_scores(case, candidate, options.top_k)
    evidence = {chunk.chunk_id: chunk.content for chunk in candidate.evidence}
    assessed = None
    judge_usage = None
    metric_errors = {}
    if judge is not None:
        try:
            if perf_counter() - started >= options.timeout_seconds:
                raise TimeoutError
            generation = evaluate_judge(judge, case, candidate.answer, evidence, candidate.receipts)
            if perf_counter() - started > options.timeout_seconds:
                raise TimeoutError
            assessed, judge_usage = generation.value, generation.usage
            for name in JUDGE_METRICS:
                value = getattr(assessed, name)
                scores[f"judge_{name}"] = value / 5 if value is not None else None
        except Exception as exc:
            metric_errors = {name: safe_error(exc) for name in applicable_metrics(case, options)
                             if name.startswith("judge_")}
    claims = assess_claims(candidate.answer, evidence, candidate.receipts, case.prohibited_claims,
                           assessed.claims if assessed else ())
    scores.update(claim_scores(claims))
    assessment = None
    if case.target == "agent" and candidate.business is not None:
        try:
            assessment, agent_scores = evaluate_agent(case, candidate, scores)
            performance = assessment.performance
            if (options.mode == "gemini" and options.input_cost_per_million_usd is not None
                    and performance.input_tokens is not None and performance.output_tokens is not None):
                cost = (performance.input_tokens * options.input_cost_per_million_usd
                        + performance.output_tokens * options.output_cost_per_million_usd) / 1_000_000
                assessment = assessment.model_copy(update={
                    "performance": performance.model_copy(update={"estimated_cost_usd": cost})})
            scores.update(agent_scores)
            if agent_scores["routing_accuracy"] is not None and case.expected_agent:
                scores["expected_route_match"] = agent_scores["routing_accuracy"]
        except (ValueError, KeyError, TypeError):
            metric_errors["agent_assessment"] = "invalid_trajectory_evidence"
    failures = classify_failures(case.case_id, scores, assessment, candidate.trace_id,
                                  metric_errors.get("agent_assessment"))
    answer_mismatch = (any(value == 0 for key, value in scores.items() if key.startswith("expected_"))
                       or scores["citation_validity"] not in {None, 1}
                       or any(claim.verdict in {"unsupported", "contradicted"} for claim in claims))
    verdict = ("fail" if answer_mismatch or (assessment and assessment.task == "fail") else assessed.verdict if assessed else
               "partial" if scores["custom_required_fact_match"] not in {None, 1} else "unscored")
    return CaseResult(
        **base, status="completed", answer=mask(candidate.answer)[0], request_id=candidate.request_id,
        trace_id=candidate.trace_id, retrieved_document_ids=list(dict.fromkeys(hit["document_id"] for hit in candidate.hits)),
        retrieval_hits=candidate.hits, context_chunk_ids=list(evidence), citations=candidate.citations,
        trajectory_observations={**candidate.observations, "task_outcome": candidate.status},
        scores=scores, metric_errors=metric_errors, claims=claims, judge=assessed, verdict=verdict,
        agent_assessment=assessment, failures=failures,
        latency_ms=(perf_counter() - started) * 1000, token_usage=candidate.usage, judge_token_usage=judge_usage,
    )


def compare_retrieval(rag, cases, k):
    selected = [case for case in cases if case.target == "rag" and case.expected_document_ids]
    comparison = {}
    for strategy in STRATEGIES:
        rows = []
        for case in selected:
            observation = {"case_id": case.case_id, "relevant_document_ids": case.expected_document_ids}
            try:
                result = rag.search(search_request(case.user_query, strategy, k))
                if strategy == "hybrid_reranked" and result.reranking == "unavailable":
                    raise RagError("reranker_unavailable", "Reranking is unavailable.")
                hits = retrieval_observation(result)
                ranking = list(dict.fromkeys(item["document_id"] for item in hits))
                observation.update(scores=retrieval_scores(ranking, case.expected_document_ids, k),
                                   retrieved_document_ids=ranking, hits=hits, latency_ms=result.latency_ms,
                                   reranking=result.reranking)
            except Exception as exc:
                observation.update(error_code=safe_error(exc))
            rows.append(observation)
        successful = [row for row in rows if "scores" in row]
        metrics = {
            name: Metric(value=round(mean(row["scores"][name] for row in successful), 6) if successful else None,
                         applicable_case_count=len(successful), failed_case_count=len(rows) - len(successful))
            for name in RETRIEVAL_METRICS
        }
        comparison[strategy] = {
            "top_k": k, "unit": "unique_documents_within_top_k_chunks",
            "metrics": {name: value.model_dump() for name, value in metrics.items()},
            "mean_retrieval_latency_ms": round(mean(row["latency_ms"] for row in successful), 3) if successful else None,
            "cases": rows,
        }
    return comparison


def run_evaluation(run, dataset, settings, *, progress=lambda row: None):
    options = run.options
    selected = dataset.select(options)
    if options.mode == "gemini" and not settings.gemini_configured:
        raise ValueError("Gemini mode requires GOOGLE_API_KEY and GEMINI_MODEL.")
    with TemporaryDirectory(prefix="agentproof-eval-index-") as directory:
        isolated = settings.model_copy(update={"qdrant_local_path": directory, "qdrant_url": ""})
        rag = RagService(isolated, llm=ExtractiveMock() if options.mode == "mock" else None,
                         trace_sink=lambda trace: None)
        try:
            rag.ingest()
            executor = CandidateExecutor(rag, options)
            if any(case.target == "agent" for case in selected):
                executor.prepare_agents()
            judge = judge_provider(settings, run.judge_model) if options.judge else None
            # Warm the model paths before recording measurements.
            for strategy in STRATEGIES if options.compare else (options.strategy,):
                try:
                    rag.search(search_request("How long does standard shipping take?", strategy, options.top_k))
                except RagError:
                    pass

            def execute(case):
                result = evaluate_case(case, executor, options, judge)
                progress(result)
                return result

            with ThreadPoolExecutor(max_workers=options.concurrency) as pool:
                results = list(pool.map(execute, selected))
            comparison = compare_retrieval(rag, selected, options.top_k) if options.compare else {}
        finally:
            rag.close()
    failed = sum(result.status == "failed" for result in results)
    metric_failures = any(result.metric_errors for result in results)
    comparison_failures = any(row["error_code"] for entry in comparison.values()
                              for row in entry["cases"] if "error_code" in row)
    final_status = ("failed" if failed == len(results) else "partial"
                    if failed or metric_failures or comparison_failures else "completed")
    completed = run.model_copy(update={"status": final_status, "completed_at": datetime.now(timezone.utc)})
    metrics = aggregate(results, options)
    for name in AGENT_METRICS:
        if any(case.target == "agent" for case in selected):
            values = [row.scores[name] for row in results if row.scores.get(name) is not None]
            errors = sum("agent_assessment" in row.metric_errors for row in results)
            metrics[name] = Metric(value=mean(values) if values else None,
                                   applicable_case_count=len(values), failed_case_count=errors)
    security = security_summary(results)
    performance = performance_summary(results)
    latency = metrics["latency_mean_ms"]
    metrics["latency_efficiency"] = Metric(
        value=min(1.0, options.performance_target_ms / latency.value) if latency.value else None,
        applicable_case_count=latency.applicable_case_count if latency.value else 0, failed_case_count=0,
    )
    reliability = reliability_score(metrics, options.reliability_weights, security)
    quality_failures = sum(row.status == "completed" and (row.verdict == "fail" or
                           (row.agent_assessment is not None and row.agent_assessment.task in {"fail", "partial"}))
                           for row in results)
    passed = sum(row.status == "completed" and row.verdict != "fail" and (
                 (row.agent_assessment is not None and row.agent_assessment.task == "pass") or
                 (row.agent_assessment is None and row.verdict == "pass")) for row in results)
    return RunSummary(
        run=completed, case_count=len(results), completed_cases=len(results) - failed, failed_cases=failed,
        metrics=metrics, retrieval_comparison=comparison, token_usage=token_totals(results, "token_usage"),
        routing=routing_summary(results), security=security, performance=performance, reliability=reliability,
        passed_cases=passed, failed_quality_cases=quality_failures,
        inconclusive_cases=len(results) - failed - passed - quality_failures,
        judge_token_usage=token_totals(results, "judge_token_usage"),
    ), results
