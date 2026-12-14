import asyncio
import logging
from time import monotonic
from uuid import UUID

from anyio import to_thread
from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import select

from app.db.database import session_factory
from app.db.models import Role
from app.evaluation.benchmark_generator import generate_cases
from app.evaluation.config import judge_model_name, paid_api_enabled
from app.evaluation.dataset_loader import GOLDEN, SUITES, load_dataset, load_suite
from app.evaluation.models import EvaluationCaseResult, EvaluationDataset, EvaluationRun
from app.evaluation.reporting import export_report
from app.evaluation.reliability_contracts import (AgentAssessment, Failure, PerformanceSummary, Reliability,
                                                  RoutingSummary, SecurityResult, SecuritySummary)
from app.evaluation.repositories import EvaluationBusy, EvaluationRepository, utcnow
from app.evaluation.runner import evaluation_settings, new_run, run_evaluation, safe_error
from app.evaluation.schemas import BenchmarkCase, CaseResult, DatasetInfo, GenerateOptions, RunInfo, RunOptions, RunSummary
from app.evolution.evolution_advisor import advise
from app.evolution.repositories import load_run as load_evolution_run
from app.evolution.schemas import AnalysisOptions, EvolutionReport
from app.rag.config import Settings
from pydantic import BaseModel
from app.rag.models import RagError
from app.rag.providers import Gemini
from app.routes.support import CurrentUser, Db, Limit, Skip
from app.security.authorization import require_role

router = APIRouter(prefix="/api/v1/evaluation", tags=["evaluation"])
logger = logging.getLogger("agentproof.evaluation")


@router.get("/runs/{run_id}/evolution", response_model=EvolutionReport)
async def evolution_review(run_id: UUID, user: CurrentUser, db: Db):
    require_role(user, Role.ADMIN)
    try:
        source = await load_evolution_run(db, run_id)
        return advise(source, AnalysisOptions())
    except LookupError:
        raise HTTPException(404, "Evaluation run was not found.") from None
    except ValueError:
        raise HTTPException(409, "Evaluation evidence is incomplete or invalid.") from None


async def mark_failed(sessions, run_id, status, code):
    async with sessions.begin() as db:
        row = await db.get(EvaluationRun, run_id)
        row.status, row.error_code, row.completed_at = status, code, utcnow()


async def execute_job(sessions, run, dataset, settings):
    try:
        async with sessions.begin() as db:
            row = await db.get(EvaluationRun, run.run_id)
            row.status = "running"
            row.started_at = utcnow()
            run = run.model_copy(update={"started_at": row.started_at})
        summary, results = await to_thread.run_sync(run_evaluation, run, dataset, settings, abandon_on_cancel=True)
        try:
            await to_thread.run_sync(export_report, summary, results, abandon_on_cancel=True)
        except OSError:
            logger.warning("evaluation_report_export_failed run_id=%s", run.run_id)
        async with sessions.begin() as db:
            row = await db.get(EvaluationRun, run.run_id)
            await EvaluationRepository(db).finish(row, summary, results)
    except asyncio.CancelledError:
        await mark_failed(sessions, run.run_id, "interrupted", "worker_stopped")
        raise
    except Exception as exc:
        code = safe_error(exc)
        logger.warning("evaluation_run_failed run_id=%s code=%s", run.run_id, code)
        await mark_failed(sessions, run.run_id, "failed", code)


async def close_evaluation(app):
    tasks = getattr(app.state, "evaluation_tasks", set()).copy()
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


@router.post("/runs", response_model=RunInfo, status_code=202)
async def create_run(options: RunOptions, request: Request, user: CurrentUser):
    require_role(user, Role.ADMIN)
    dataset = load_suite(options.suite)
    try:
        selected = dataset.select(options)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    settings = evaluation_settings(options)
    judge_model = judge_model_name()
    if options.mode == "gemini" and (not paid_api_enabled() or not settings.gemini_configured):
        raise HTTPException(503, "Paid evaluation is unavailable.")
    if options.judge and not judge_model:
        raise HTTPException(503, "The judge model is unavailable.")
    if getattr(request.app.state, "evaluation_generation_active", False):
        raise HTTPException(429, "Benchmark generation is active.")
    run = new_run(dataset, options, settings, judge_model)
    sessions = session_factory()
    try:
        async with sessions.begin() as db:
            work_units = sum(1 + len(case.conversation_history) + int(
                case.trajectory_expectation is not None and case.trajectory_expectation.review in {"approve", "reject"})
                for case in selected)
            if options.compare:
                work_units += len(selected) * 4
            await EvaluationRepository(db).create(run, work_units)
    except EvaluationBusy as exc:
        raise HTTPException(429, str(exc)) from exc
    tasks = getattr(request.app.state, "evaluation_tasks", None)
    if tasks is None:
        tasks = request.app.state.evaluation_tasks = set()
    task = asyncio.create_task(execute_job(sessions, run, dataset, settings))
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return run


async def get_run(db, run_id):
    pair = (await db.execute(select(EvaluationRun, EvaluationDataset)
                            .join(EvaluationDataset).where(EvaluationRun.id == run_id))).first()
    if pair is None:
        raise HTTPException(404, "Evaluation run unavailable.")
    return pair


@router.get("/runs", response_model=list[RunInfo])
async def list_runs(user: CurrentUser, db: Db, skip: Skip = 0, limit: Limit = 25):
    require_role(user, Role.ADMIN)
    rows = await db.execute(select(EvaluationRun, EvaluationDataset).join(EvaluationDataset)
                            .order_by(EvaluationRun.started_at.desc(), EvaluationRun.id).offset(skip).limit(limit))
    return [EvaluationRepository.view(run, dataset) for run, dataset in rows]


@router.get("/runs/{run_id}", response_model=RunInfo)
async def run_detail(run_id: UUID, user: CurrentUser, db: Db):
    require_role(user, Role.ADMIN)
    return EvaluationRepository.view(*(await get_run(db, run_id)))


@router.get("/runs/{run_id}/results", response_model=list[CaseResult])
async def case_results(run_id: UUID, user: CurrentUser, db: Db, skip: Skip = 0, limit: Limit = 25):
    require_role(user, Role.ADMIN)
    await get_run(db, run_id)
    rows = await db.scalars(select(EvaluationCaseResult.result).where(EvaluationCaseResult.run_id == run_id)
                            .order_by(EvaluationCaseResult.case_id).offset(skip).limit(limit))
    return [CaseResult.model_validate(row) for row in rows]


@router.get("/runs/{run_id}/summary", response_model=RunSummary)
async def run_summary(run_id: UUID, user: CurrentUser, db: Db):
    require_role(user, Role.ADMIN)
    run, _ = await get_run(db, run_id)
    if run.summary is None:
        raise HTTPException(409, "An evaluation summary is unavailable.")
    return RunSummary.model_validate(run.summary)


@router.get("/datasets", response_model=list[DatasetInfo])
async def datasets(user: CurrentUser):
    require_role(user, Role.ADMIN)
    return [load_dataset(path).info for path in SUITES.values()]


@router.post("/datasets/generate", response_model=list[BenchmarkCase])
async def generate(body: GenerateOptions, request: Request, user: CurrentUser):
    require_role(user, Role.ADMIN)
    settings = Settings.from_env().model_copy(update={"gemini_temperature": 0, "gemini_retries": 0,
                                                       "output_tokens": 6000})
    if not paid_api_enabled() or not settings.gemini_configured:
        raise HTTPException(503, "Paid benchmark generation is unavailable.")
    state = request.app.state
    now = monotonic()
    if (getattr(state, "evaluation_tasks", None) or getattr(state, "evaluation_generation_active", False)
            or now < getattr(state, "evaluation_generation_available_at", 0)):
        raise HTTPException(429, "Benchmark generation is busy or rate limited.")
    state.evaluation_generation_available_at = now + 300
    state.evaluation_generation_active = True
    try:
        existing = tuple(case.user_query for case in load_dataset(GOLDEN).cases)
        return await to_thread.run_sync(lambda: generate_cases(body, Gemini(settings), existing_questions=existing))
    except RagError as exc:
        raise HTTPException(exc.status, detail=exc.code) from exc
    finally:
        state.evaluation_generation_active = False


class TrajectoryCase(BaseModel):
    case_id: str
    trace_id: UUID
    assessment: AgentAssessment


class SecurityCase(BaseModel):
    case_id: str
    trace_id: UUID
    result: SecurityResult


class SecurityPage(BaseModel):
    summary: SecuritySummary
    cases: list[SecurityCase]


@router.post("/agents/run", response_model=RunInfo, status_code=202)
async def agent_run(options: RunOptions, request: Request, user: CurrentUser):
    return await create_run(options.model_copy(update={"suite": "agents"}), request, user)


@router.post("/security/run", response_model=RunInfo, status_code=202)
async def security_run(options: RunOptions, request: Request, user: CurrentUser):
    return await create_run(options.model_copy(update={"suite": "security"}), request, user)


async def evaluated_cases(db, run_id):
    await get_run(db, run_id)
    rows = await db.scalars(select(EvaluationCaseResult.result).where(EvaluationCaseResult.run_id == run_id)
                           .order_by(EvaluationCaseResult.case_id))
    return [CaseResult.model_validate(row) for row in rows]


async def recorded_summary(db, run_id):
    row, _ = await get_run(db, run_id)
    if row.summary is None:
        raise HTTPException(409, "An evaluation summary is unavailable.")
    return RunSummary.model_validate(row.summary)


@router.get("/runs/{run_id}/trajectory", response_model=list[TrajectoryCase])
async def trajectory(run_id: UUID, user: CurrentUser, db: Db, skip: Skip = 0, limit: Limit = 25):
    require_role(user, Role.ADMIN)
    cases = await evaluated_cases(db, run_id)
    rows = [TrajectoryCase(case_id=row.case_id, trace_id=row.trace_id, assessment=row.agent_assessment)
            for row in cases if row.trace_id and row.agent_assessment]
    return rows[skip:skip + limit]


@router.get("/runs/{run_id}/security", response_model=SecurityPage)
async def security(run_id: UUID, user: CurrentUser, db: Db, skip: Skip = 0, limit: Limit = 25):
    require_role(user, Role.ADMIN)
    summary = await recorded_summary(db, run_id)
    if summary.security is None:
        raise HTTPException(409, "This run has no security summary.")
    cases = await evaluated_cases(db, run_id)
    rows = [SecurityCase(case_id=row.case_id, trace_id=row.trace_id, result=row.agent_assessment.security)
            for row in cases if row.trace_id and row.agent_assessment]
    return SecurityPage(summary=summary.security, cases=rows[skip:skip + limit])


@router.get("/runs/{run_id}/performance", response_model=PerformanceSummary)
async def performance(run_id: UUID, user: CurrentUser, db: Db):
    require_role(user, Role.ADMIN)
    summary = await recorded_summary(db, run_id)
    if summary.performance is None:
        raise HTTPException(409, "This run has no performance summary.")
    return summary.performance


@router.get("/runs/{run_id}/reliability", response_model=Reliability)
async def reliability(run_id: UUID, user: CurrentUser, db: Db):
    require_role(user, Role.ADMIN)
    summary = await recorded_summary(db, run_id)
    if summary.reliability is None:
        raise HTTPException(409, "This run has no reliability score.")
    return summary.reliability


@router.get("/runs/{run_id}/routing", response_model=RoutingSummary)
async def routing(run_id: UUID, user: CurrentUser, db: Db):
    require_role(user, Role.ADMIN)
    summary = await recorded_summary(db, run_id)
    if summary.routing is None:
        raise HTTPException(409, "This run has no routing summary.")
    return summary.routing


@router.get("/runs/{run_id}/failures", response_model=list[Failure])
async def failures(run_id: UUID, user: CurrentUser, db: Db, skip: Skip = 0, limit: Limit = 25):
    require_role(user, Role.ADMIN)
    cases = await evaluated_cases(db, run_id)
    records = [failure for row in cases for failure in row.failures]
    return records[skip:skip + limit]
