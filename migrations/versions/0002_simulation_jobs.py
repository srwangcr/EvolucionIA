"""simulation jobs queue

Revision ID: 0002_simulation_jobs
Revises: 0001_initial_schema
Create Date: 2026-11-28 00:00:00
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0002_simulation_jobs"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "simulation_jobs",
        sa.Column("job_id", sa.String(length=36), primary_key=True),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("priority", sa.Integer(), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("error", sa.String(length=2000), nullable=True),
        sa.Column("worker_id", sa.String(length=80), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        if_not_exists=True,
    )
    op.create_index(op.f("ix_simulation_jobs_status"), "simulation_jobs", ["status"], unique=False, if_not_exists=True)
    op.create_index(op.f("ix_simulation_jobs_created_at"), "simulation_jobs", ["created_at"], unique=False, if_not_exists=True)
    op.create_index("ix_simulation_jobs_status_created", "simulation_jobs", ["status", "created_at"], unique=False, if_not_exists=True)
    op.create_index("ix_simulation_jobs_worker", "simulation_jobs", ["worker_id"], unique=False, if_not_exists=True)


def downgrade() -> None:
    op.drop_index("ix_simulation_jobs_worker", table_name="simulation_jobs")
    op.drop_index("ix_simulation_jobs_status_created", table_name="simulation_jobs")
    op.drop_index(op.f("ix_simulation_jobs_created_at"), table_name="simulation_jobs")
    op.drop_index(op.f("ix_simulation_jobs_status"), table_name="simulation_jobs")
    op.drop_table("simulation_jobs")
