import csv
import json
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select

from app.evaluation.models import EvaluationCaseResult, EvaluationRun
from app.evaluation.schemas import CaseResult, RunSummary


@dataclass(frozen=True)
class EvaluationEvidence:
    summary: RunSummary
    cases: tuple[CaseResult, ...]

    def __post_init__(self):
        summary = self.summary
        ids = {row.case_id for row in self.cases}
        failed = sum(row.status == "failed" for row in self.cases)
        if (len(ids) != len(self.cases) or len(ids) != summary.case_count or
                failed != summary.failed_cases or len(ids) - failed != summary.completed_cases):
            raise ValueError("Evaluation summary and case rows do not reconcile.")
        if summary.run.status not in {"completed", "partial", "failed", "interrupted"}:
            raise ValueError("Evaluation must reach a terminal state before analysis.")


JSON_FIELDS = {"retrieved_document_ids", "retrieval_hits", "context_chunk_ids", "citations",
               "trajectory_observations", "agent_assessment", "failures", "scores", "metric_errors",
               "claims", "judge", "token_usage", "judge_token_usage"}


def load_report(directory: Path) -> EvaluationEvidence:
    summary = RunSummary.model_validate_json((directory / "summary.json").read_bytes())
    if directory.name != str(summary.run.run_id):
        # Exports can be moved, but a directory named for a different run is a likely mix-up.
        from uuid import UUID
        try:
            directory_id = UUID(directory.name)
        except ValueError:
            directory_id = None
        if directory_id is not None and directory_id != summary.run.run_id:
            raise ValueError("Report directory and summary run IDs differ.")
    cases = []
    with (directory / "case_results.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            values = {key: json.loads(value) if key in JSON_FIELDS else value
                      for key, value in row.items() if key in CaseResult.model_fields and value not in ("", None)}
            cases.append(CaseResult.model_validate(values))
    return EvaluationEvidence(summary, tuple(cases))


async def load_run(db, run_id) -> EvaluationEvidence:
    run = await db.get(EvaluationRun, run_id)
    if run is None:
        raise LookupError("Evaluation run was not found.")
    if run.summary is None:
        raise ValueError("Evaluation run has no recorded summary.")
    summary = RunSummary.model_validate(run.summary)
    if summary.run.run_id != run_id:
        raise ValueError("Evaluation summary run ID does not match the requested run.")
    rows = await db.scalars(select(EvaluationCaseResult.result)
                           .where(EvaluationCaseResult.run_id == run_id)
                           .order_by(EvaluationCaseResult.case_id))
    return EvaluationEvidence(summary, tuple(CaseResult.model_validate(row) for row in rows))
