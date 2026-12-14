from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, text

from app.evaluation.models import EvaluationCaseResult, EvaluationDataset, EvaluationMetric, EvaluationRun
from app.evaluation.schemas import DatasetInfo, RunInfo


def utcnow():
    return datetime.now(timezone.utc)


class EvaluationBusy(Exception):
    pass


class EvaluationRepository:
    def __init__(self, db):
        self.db = db

    async def create(self, run: RunInfo, work_units: int):
        now = utcnow()
        if self.db.bind.dialect.name == "postgresql":
            # Serialize admission across workers, then release at commit.
            await self.db.execute(text("SELECT pg_advisory_xact_lock(70205001)"))
        active = await self.db.scalar(select(EvaluationRun.id).where(
            EvaluationRun.status.in_(("queued", "running")), EvaluationRun.deadline > now).limit(1))
        if active is not None:
            raise EvaluationBusy("An evaluation is already active.")
        if run.options.mode == "gemini":
            count = await self.db.scalar(select(func.count()).select_from(EvaluationRun).where(
                EvaluationRun.execution_mode == "gemini", EvaluationRun.started_at > now - timedelta(hours=1)))
            if count >= 2:
                raise EvaluationBusy("The paid evaluation limit for this hour has been reached.")
        dataset_id = await self.db.scalar(select(EvaluationDataset.id).where(
            EvaluationDataset.fingerprint == run.dataset.fingerprint))
        if dataset_id is None:
            dataset = EvaluationDataset(**run.dataset.model_dump())
            self.db.add(dataset)
            await self.db.flush()
            dataset_id = dataset.id
        self.db.add(EvaluationRun(
            id=run.run_id, dataset_id=dataset_id, model_name=run.model_name, judge_model=run.judge_model,
            prompt_version=run.prompt_version, retrieval_strategy=run.options.strategy,
            execution_mode=run.options.mode, configuration={
                "options": run.options.model_dump(), "embedding_model": run.embedding_model,
                "reranker_model": run.reranker_model, "application_version": run.application_version,
                "rag_parameters": run.rag_parameters,
            }, status=run.status, started_at=run.started_at,
            deadline=now + timedelta(seconds=300 + work_units * run.options.timeout_seconds),
        ))

    async def finish(self, row, summary, results):
        row.status = summary.run.status
        row.completed_at = summary.run.completed_at
        row.summary = summary.model_dump(mode="json")
        self.db.add_all([
            EvaluationCaseResult(
                run_id=row.id, case_id=result.case_id, actual_answer=result.answer, trace_id=result.trace_id,
                retrieved_document_ids=result.retrieved_document_ids, metric_scores=result.scores,
                unsupported_claims=[claim.model_dump() for claim in result.claims
                                    if claim.verdict in {"unsupported", "contradicted"}],
                verdict=result.verdict, latency_ms=result.latency_ms,
                error_details={"execution": result.error_code, "metrics": result.metric_errors},
                result=result.model_dump(mode="json"),
            ) for result in results
        ])
        self.db.add_all([
            EvaluationMetric(run_id=row.id, metric_name=name, metric_value=metric.value,
                             applicable_case_count=metric.applicable_case_count, failed_case_count=metric.failed_case_count)
            for name, metric in summary.metrics.items()
        ])

    @staticmethod
    def view(row, dataset) -> RunInfo:
        deadline = row.deadline if row.deadline.tzinfo else row.deadline.replace(tzinfo=timezone.utc)
        interrupted = row.status in {"queued", "running"} and deadline <= utcnow()
        return RunInfo(
            run_id=row.id, dataset=DatasetInfo.model_validate(dataset, from_attributes=True),
            **row.configuration, model_name=row.model_name, judge_model=row.judge_model,
            prompt_version=row.prompt_version, status="interrupted" if interrupted else row.status,
            started_at=row.started_at, completed_at=row.completed_at,
            error_code="worker_deadline_expired" if interrupted else row.error_code,
        )
