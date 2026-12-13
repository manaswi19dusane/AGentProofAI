"""Establish the existing users and classifier tickets schema."""

from alembic import op
import sqlalchemy as sa

revision = "0001_legacy"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    inspector = sa.inspect(op.get_bind())
    tables = set(inspector.get_table_names())
    legacy = {
        "users": {"id", "email", "hashed_password", "created_at"},
        "tickets": {"id", "text", "predicted_category", "created_at"},
    }
    if tables & legacy.keys():
        for name, columns in legacy.items():
            if name not in tables or columns != {column["name"] for column in inspector.get_columns(name)}:
                raise RuntimeError("The existing users and tickets schema does not match the legacy baseline.")
        return

    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("email", sa.String(255), nullable=False),
        sa.Column("hashed_password", sa.String(255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_users_id", "users", ["id"])
    op.create_index("ix_users_email", "users", ["email"], unique=True)
    op.create_table(
        "tickets",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("predicted_category", sa.String(255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_tickets_id", "tickets", ["id"])


def downgrade():
    raise RuntimeError("Downgrading below the legacy baseline would remove the users and tickets schema.")
