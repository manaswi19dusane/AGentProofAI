"""Persist Phase 5A evaluation datasets, runs, case results and metrics."""

from alembic import op
import sqlalchemy as sa

revision = "0004_phase5a"
down_revision = "0003_phase4b"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "evaluation_datasets",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.String(160), nullable=False),
        sa.Column("version", sa.String(80), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("fingerprint", sa.String(64), nullable=False, unique=True),
        sa.Column("label_status", sa.String(12), nullable=False),
        sa.Column("case_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_table(
        "evaluation_runs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("dataset_id", sa.Uuid(), sa.ForeignKey("evaluation_datasets.id"), nullable=False),
        sa.Column("model_name", sa.String(160), nullable=False),
        sa.Column("judge_model", sa.String(160)),
        sa.Column("prompt_version", sa.String(80)),
        sa.Column("retrieval_strategy", sa.String(32), nullable=False),
        sa.Column("execution_mode", sa.String(12), nullable=False),
        sa.Column("configuration", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("deadline", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("error_code", sa.String(80)),
        sa.Column("summary", sa.JSON()),
    )
    op.create_index("ix_evaluation_runs_dataset_id", "evaluation_runs", ["dataset_id"])
    op.create_index("ix_evaluation_runs_started_at", "evaluation_runs", ["started_at"])
    op.create_index("ix_evaluation_runs_status_deadline", "evaluation_runs", ["status", "deadline"])
    op.create_table(
        "evaluation_case_results",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("evaluation_runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("case_id", sa.String(80), nullable=False),
        sa.Column("actual_answer", sa.Text()),
        sa.Column("trace_id", sa.Uuid()),
        sa.Column("retrieved_document_ids", sa.JSON(), nullable=False),
        sa.Column("metric_scores", sa.JSON(), nullable=False),
        sa.Column("unsupported_claims", sa.JSON(), nullable=False),
        sa.Column("verdict", sa.String(32)),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("error_details", sa.JSON(), nullable=False),
        sa.Column("result", sa.JSON(), nullable=False),
        sa.UniqueConstraint("run_id", "case_id"),
    )
    op.create_table(
        "evaluation_metrics",
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("evaluation_runs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("metric_name", sa.String(96), primary_key=True),
        sa.Column("metric_value", sa.Float()),
        sa.Column("applicable_case_count", sa.Integer(), nullable=False),
        sa.Column("failed_case_count", sa.Integer(), nullable=False),
    )


def downgrade():
    op.drop_table("evaluation_metrics")
    op.drop_table("evaluation_case_results")
    op.drop_table("evaluation_runs")
    op.drop_table("evaluation_datasets")
